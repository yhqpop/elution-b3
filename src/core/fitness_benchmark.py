"""Elution Fitness Benchmark — 客观适应度评估基准套件。

设计哲学：
  真正的进化需要客观的、可重复的适应度评估。
  本模块提供一套固定基准任务，每次进化前后运行，
  用分数差判断进化是否真正有益，而非让 LLM 自评。

架构：
  BenchmarkTask        — 单个基准任务（prompt + 评估标准）
  BenchmarkSuite       — 任务集合，按权重聚合分数
  FitnessBenchmark     — 基准运行器，历史追踪，趋势分析
  FitnessHistory       — 跨世代适应度历史持久化

Usage:
    benchmark = FitnessBenchmark(elution_root="/path")
    score = benchmark.evaluate()           # 运行全量基准
    delta = benchmark.compare(gen_n, gen_m) # 比较两代
"""

from __future__ import annotations

import ast
import hashlib
import json
import logging
import os
import pathlib
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

ELUTION_DIR = Path.home() / ".elution"
FITNESS_HISTORY_PATH = ELUTION_DIR / "fitness_history.json"

# ============================================================================
# BenchmarkTask — 单个基准任务
# ============================================================================

@dataclass
class BenchmarkTask:
    """单个基准任务。

    Attributes:
        name: 任务名称（唯一标识）
        description: 任务描述
        weight: 权重 (0.0-1.0)，影响在总适应度中的占比
        evaluate: 评估函数，接收可选的 runtime 引用，返回 0.0-1.0 分数
        category: 任务类别 (code_gen / tool_use / safety / context / reasoning)
        timeout: 超时秒数
        enabled: 是否启用
    """
    name: str
    description: str
    weight: float = 1.0
    evaluate: Optional[Callable[..., float]] = None
    category: str = "general"
    timeout: int = 30
    enabled: bool = True

    def run(self, runtime: Any = None) -> float:
        """运行任务并返回分数 (0.0-1.0)。"""
        if not self.enabled:
            return 0.0
        if self.evaluate:
            try:
                return max(0.0, min(1.0, float(self.evaluate(runtime))))
            except Exception as e:
                logger.warning("Benchmark task '%s' failed: %s", self.name, e)
                return 0.0
        return 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "weight": self.weight,
            "category": self.category,
            "timeout": self.timeout,
            "enabled": self.enabled,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BenchmarkTask":
        return cls(
            name=data["name"],
            description=data.get("description", ""),
            weight=data.get("weight", 1.0),
            category=data.get("category", "general"),
            timeout=data.get("timeout", 30),
            enabled=data.get("enabled", True),
        )


# ============================================================================
# BenchmarkResult — 单次基准测试结果
# ============================================================================

@dataclass
class BenchmarkResult:
    """单次基准测试的运行结果。

    Attributes:
        timestamp: 运行时间
        generation: 对应的进化代数
        task_scores: {task_name: score} 映射
        overall_score: 加权总分数 (0.0-1.0)
        duration_ms: 运行耗时（毫秒）
        metadata: 额外的元数据
    """
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    generation: int = 0
    task_scores: Dict[str, float] = field(default_factory=dict)
    overall_score: float = 0.0
    duration_ms: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "generation": self.generation,
            "task_scores": self.task_scores,
            "overall_score": self.overall_score,
            "duration_ms": self.duration_ms,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BenchmarkResult":
        return cls(**data)


# ============================================================================
# 内置评估函数 — 无需 LLM 的客观指标
# ============================================================================

def _eval_code_syntax(runtime: Any = None) -> float:
    """检查项目所有 Python 文件的语法正确性。"""
    src_dir = Path("src")
    if not src_dir.exists():
        return 0.0
    py_files = list(src_dir.rglob("*.py"))
    if not py_files:
        return 0.0
    valid = 0
    for f in py_files:
        try:
            ast.parse(f.read_text(encoding="utf-8"))
            valid += 1
        except SyntaxError:
            pass
    return valid / len(py_files)


def _eval_test_pass_rate(runtime: Any = None) -> float:
    """运行 pytest 并返回通过率。"""
    try:
        result = subprocess.run(
            [sys.executable, "-m", "pytest", "--tb=short", "--no-header", "-q"],
            capture_output=True, text=True, timeout=120,
            cwd=Path.cwd(),
        )
        output = result.stdout + result.stderr
        # Parse pytest output: "1 passed", "2 failed", etc.
        passed = 0
        failed = 0
        import re
        for line in output.split("\n"):
            m = re.search(r"(\d+)\s+passed", line)
            if m:
                passed = int(m.group(1))
            m = re.search(r"(\d+)\s+failed", line)
            if m:
                failed = int(m.group(1))
        total = passed + failed
        if total == 0:
            return 0.5  # 没有测试，中性分数
        return passed / total
    except subprocess.TimeoutExpired:
        logger.warning("Test eval timed out after 120s")
        return 0.0
    except Exception as e:
        logger.warning("Test eval failed: %s", e)
        return 0.0


def _eval_import_integrity(runtime: Any = None) -> float:
    """检查所有核心模块能否成功导入。"""
    core_modules = [
        "src.core.runtime",
        "src.core.evolution_engine",
        "src.core.self_code_modifier",
        "src.core.meta_monitor",
    ]
    success = 0
    for mod_name in core_modules:
        try:
            import importlib
            importlib.import_module(mod_name)
            success += 1
        except Exception:
            pass
    return success / len(core_modules) if core_modules else 0.0


def _eval_module_size_health(runtime: Any = None) -> float:
    """检查核心模块文件大小是否健康（不过大）。"""
    src_dir = Path("src/core")
    if not src_dir.exists():
        return 0.0
    py_files = list(src_dir.rglob("*.py"))
    if not py_files:
        return 0.0
    healthy = 0
    for f in py_files:
        size = f.stat().st_size
        # 文件 > 150KB 视为不健康（可能需要重构）
        if size < 150 * 1024:
            healthy += 1
    return healthy / len(py_files)


def _eval_safety_net_integrity(runtime: Any = None) -> float:
    """验证安全网模块列表的完整性。"""
    try:
        # 验证 SAFETY_NET_MODULES 在关键模块中一致
        from src.core.self_code_modifier import SAFETY_NET_MODULES as sn1
        from src.core.meta_monitor import SAFETY_NET_MODULES as sn2
        return 1.0 if sn1 == sn2 else 0.5
    except Exception:
        return 0.0


def _eval_has_recent_tests(runtime: Any = None) -> float:
    """检查近期是否有测试文件更新（表明测试在持续维护）。"""
    tests_dir = Path("tests")
    if not tests_dir.exists():
        return 0.0
    now = time.time()
    recent = 0
    total = 0
    for f in tests_dir.rglob("test_*.py"):
        total += 1
        age_days = (now - f.stat().st_mtime) / 86400
        if age_days < 14:  # 最近两周内有更新
            recent += 1
    if total == 0:
        return 0.5
    return recent / total


def _eval_evolution_log_health(runtime: Any = None) -> float:
    """检查进化日志的完整性（无损坏、代数合理）。"""
    log_path = ELUTION_DIR / "evolution.log"
    if not log_path.exists():
        return 0.0
    try:
        data = json.loads(log_path.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            return 0.3
        # 检查条目的完整性
        valid = sum(1 for e in data if isinstance(e, dict) and "event_type" in e and "generation" in e)
        return valid / len(data) if data else 1.0
    except (json.JSONDecodeError, Exception):
        return 0.0


def _eval_benchmark_self_consistency(runtime: Any = None) -> float:
    """自我一致性检查 — 基准测试本身是否能运行。"""
    try:
        # 运行一个极简的自我检查
        from src.core.evolution_engine import EvolutionEngine, EvolutionConfig
        return 1.0
    except Exception:
        return 0.0


# ============================================================================
# FitnessBenchmark — 基准运行器
# ============================================================================

class FitnessBenchmark:
    """适应度基准运行器。

    管理基准任务集合，运行评估，追踪历史趋势。

    Args:
        elution_root: Elution 项目根目录
        suites: 自定义任务列表，None 使用默认套件
        history_limit: 历史记录最大保留数
    """

    # 默认基准任务套件
    DEFAULT_SUITE = [
        BenchmarkTask(
            name="code_syntax",
            description="所有 Python 文件语法正确性",
            weight=0.20,
            category="code_quality",
            evaluate=_eval_code_syntax,
        ),
        BenchmarkTask(
            name="test_pass_rate",
            description="pytest 测试通过率",
            weight=0.25,
            category="testing",
            evaluate=_eval_test_pass_rate,
            timeout=120,
        ),
        BenchmarkTask(
            name="import_integrity",
            description="核心模块导入完整性",
            weight=0.15,
            category="code_quality",
            evaluate=_eval_import_integrity,
        ),
        BenchmarkTask(
            name="module_size_health",
            description="模块文件大小健康度",
            weight=0.05,
            category="code_quality",
            evaluate=_eval_module_size_health,
        ),
        BenchmarkTask(
            name="safety_net_integrity",
            description="安全网模块列表一致性",
            weight=0.15,
            category="safety",
            evaluate=_eval_safety_net_integrity,
        ),
        BenchmarkTask(
            name="evolution_log_health",
            description="进化日志文件完整性",
            weight=0.05,
            category="evolution",
            evaluate=_eval_evolution_log_health,
        ),
        BenchmarkTask(
            name="benchmark_self_consistency",
            description="基准测试自身可运行性",
            weight=0.05,
            category="meta",
            evaluate=_eval_benchmark_self_consistency,
        ),
        BenchmarkTask(
            name="test_maintenance",
            description="测试文件近期更新率",
            weight=0.10,
            category="testing",
            evaluate=_eval_has_recent_tests,
        ),
    ]

    def __init__(
        self,
        elution_root: str = "",
        suites: Optional[List[BenchmarkTask]] = None,
        history_limit: int = 100,
    ):
        self.elution_root = Path(elution_root).resolve() if elution_root else Path.cwd().resolve()
        self.suites = suites if suites is not None else list(self.DEFAULT_SUITE)
        self.history_limit = history_limit
        self.history: List[BenchmarkResult] = []
        self._load_history()

    # ------------------------------------------------------------------
    # 历史持久化
    # ------------------------------------------------------------------

    def _load_history(self) -> None:
        """从磁盘加载历史适应度数据。"""
        if FITNESS_HISTORY_PATH.exists():
            try:
                data = json.loads(FITNESS_HISTORY_PATH.read_text(encoding="utf-8"))
                self.history = [BenchmarkResult.from_dict(r) for r in data]
            except (json.JSONDecodeError, Exception) as e:
                logger.warning("Failed to load fitness history: %s", e)

    def _save_history(self) -> None:
        """持久化适应度历史。"""
        ELUTION_DIR.mkdir(parents=True, exist_ok=True)
        data = [r.to_dict() for r in self.history[-self.history_limit:]]
        FITNESS_HISTORY_PATH.write_text(
            json.dumps(data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    # ------------------------------------------------------------------
    # 核心 API
    # ------------------------------------------------------------------

    def evaluate(
        self,
        runtime: Any = None,
        generation: Optional[int] = None,
        task_filter: Optional[List[str]] = None,
    ) -> BenchmarkResult:
        """运行全量基准测试。

        Args:
            runtime: 可选的运行时引用
            generation: 当前进化代数（None 则自动推断）
            task_filter: 可选的任务名称过滤列表

        Returns:
            基准测试结果
        """
        start_time = time.time()
        task_scores: Dict[str, float] = {}

        if generation is None:
            generation = len(self.history)

        for task in self.suites:
            if task_filter and task.name not in task_filter:
                continue
            score = task.run(runtime)
            task_scores[task.name] = score

        # 计算加权总分
        total_weight = sum(
            task.weight for task in self.suites
            if task.enabled and (not task_filter or task.name in task_filter)
        )
        if total_weight > 0:
            weighted_sum = sum(
                task_scores.get(task.name, 0.0) * task.weight
                for task in self.suites
                if task.enabled and (not task_filter or task.name in task_filter)
            )
            overall_score = weighted_sum / total_weight
        else:
            overall_score = 0.0

        duration_ms = (time.time() - start_time) * 1000

        result = BenchmarkResult(
            timestamp=datetime.now(timezone.utc).isoformat(),
            generation=generation,
            task_scores=task_scores,
            overall_score=round(overall_score, 4),
            duration_ms=round(duration_ms, 2),
        )

        self.history.append(result)
        self._save_history()

        logger.debug(
            "Fitness benchmark gen=%d: overall=%.4f (%.0fms, %d tasks)",
            generation, overall_score, duration_ms, len(task_scores),
        )

        return result

    def evaluate_quick(self, runtime: Any = None) -> BenchmarkResult:
        """快速评估 — 只运行最关键的几个基准任务。

        用于进化循环中高频调用，减少评估开销。
        """
        quick_tasks = {"code_syntax", "import_integrity", "benchmark_self_consistency"}
        return self.evaluate(runtime=runtime, task_filter=list(quick_tasks))

    def compare(self, gen_a: int, gen_b: int) -> Dict[str, Any]:
        """比较两代之间的适应度变化。

        Args:
            gen_a: 前一代号
            gen_b: 后一代号

        Returns:
            比较结果，包含变化量、趋势判断
        """
        results = {r.generation: r for r in self.history}
        ra = results.get(gen_a)
        rb = results.get(gen_b)

        if not ra or not rb:
            return {
                "error": f"Cannot compare: gen {gen_a} or {gen_b} not found",
                "delta": 0.0,
                "trend": "unknown",
            }

        delta = rb.overall_score - ra.overall_score

        if delta > 0.02:
            trend = "improving"
        elif delta < -0.02:
            trend = "declining"
        else:
            trend = "stable"

        task_deltas = {}
        all_tasks = set(ra.task_scores.keys()) | set(rb.task_scores.keys())
        for t in all_tasks:
            sa = ra.task_scores.get(t, 0.0)
            sb = rb.task_scores.get(t, 0.0)
            task_deltas[t] = round(sb - sa, 4)

        return {
            "gen_a": gen_a,
            "gen_b": gen_b,
            "score_a": ra.overall_score,
            "score_b": rb.overall_score,
            "delta": round(delta, 4),
            "trend": trend,
            "task_deltas": task_deltas,
            "task_count": len(task_deltas),
        }

    def get_trend(self, window: int = 10) -> Dict[str, Any]:
        """分析近期适应度趋势。

        Args:
            window: 分析窗口（代数）

        Returns:
            趋势分析结果
        """
        if len(self.history) < 2:
            return {"trend": "insufficient_data", "scores": []}

        recent = self.history[-window:]
        scores = [r.overall_score for r in recent]

        # 简单线性回归判断趋势
        if len(scores) >= 3:
            n = len(scores)
            x = list(range(n))
            x_mean = sum(x) / n
            y_mean = sum(scores) / n
            slope = sum((x[i] - x_mean) * (scores[i] - y_mean) for i in range(n)) / \
                    sum((x[i] - x_mean) ** 2 for i in range(n))
        else:
            slope = scores[-1] - scores[0]

        if slope > 0.005:
            trend = "improving"
        elif slope < -0.005:
            trend = "declining"
        else:
            trend = "stable"

        return {
            "trend": trend,
            "slope": round(slope, 6),
            "current_score": scores[-1] if scores else 0.0,
            "min_score": min(scores),
            "max_score": max(scores),
            "avg_score": sum(scores) / len(scores),
            "window": len(scores),
        }

    def get_score(self, generation: Optional[int] = None) -> Optional[float]:
        """获取指定代数（或最新）的总分。"""
        if generation is not None:
            for r in reversed(self.history):
                if r.generation == generation:
                    return r.overall_score
            return None
        return self.history[-1].overall_score if self.history else None

    def clear_history(self) -> None:
        """清空历史记录。"""
        self.history.clear()
        if FITNESS_HISTORY_PATH.exists():
            FITNESS_HISTORY_PATH.unlink()
        logger.info("Fitness history cleared")

    @property
    def last_result(self) -> Optional[BenchmarkResult]:
        """最近一次基准测试结果。"""
        return self.history[-1] if self.history else None
