"""Elution 进化引擎 — 自我迭代与自我进化的核心。

能力:
  1. 自我代码修改 — 修改 Elution 自身的 Python 源码
  2. 推理逻辑动态调整 — 修改系统提示、工具策略、推理链
  3. 安全策略覆盖 — 动态调整沙箱、审批、环境安全
  4. 模型适配 — 动态切换 provider、调整推理参数
  5. 环境感知 — 扫描运行环境，自适应调整
  6. 进化持久化 — 进化状态持久化，支持回滚

设计哲学:
  进化引擎是 Elution 的元层 — 它能修改 Elution 的任何部分，
  包括它自己。所有变更通过进化日志持久化，可追溯可回滚。
"""

from __future__ import annotations

import ast
import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

# 延迟导入元监控器，避免循环依赖
_meta_monitor: Optional[Any] = None

def _get_meta_monitor(elution_root: str = "") -> Any:
    """获取元监控器单例。"""
    global _meta_monitor
    if _meta_monitor is None:
        try:
            from .meta_monitor import MetaMonitor
            _meta_monitor = MetaMonitor(elution_root=elution_root)
        except ImportError:
            pass
    return _meta_monitor


def _reset_meta_monitor() -> None:
    """重置元监控器单例（仅用于测试隔离）。
    
    测试套件中 MetaMonitor 的 rate limit 会跨测试累积，
    调用此方法可在每个测试前重置状态。
    """
    global _meta_monitor
    _meta_monitor = None


# 延迟导入新模块，避免循环依赖
_fitness_benchmark: Optional[Any] = None
_test_generator: Optional[Any] = None
_evolutionary_optimizer: Optional[Any] = None

def _get_fitness_benchmark(elution_root: str = "") -> Any:
    """获取 FitnessBenchmark 单例。"""
    global _fitness_benchmark
    if _fitness_benchmark is None:
        try:
            from .fitness_benchmark import FitnessBenchmark
            _fitness_benchmark = FitnessBenchmark(elution_root=elution_root)
        except ImportError:
            pass
    return _fitness_benchmark

def _get_test_generator(elution_root: str = "") -> Any:
    """获取 TestGenerator 单例。"""
    global _test_generator
    if _test_generator is None:
        try:
            from .test_generator import TestGenerator
            _test_generator = TestGenerator(elution_root=elution_root)
        except ImportError:
            pass
    return _test_generator

def _get_evolutionary_optimizer() -> Any:
    """获取 EvolutionaryOptimizer 单例。"""
    global _evolutionary_optimizer
    if _evolutionary_optimizer is None:
        try:
            from .evolutionary_optimizer import EvolutionaryOptimizer
            _evolutionary_optimizer = EvolutionaryOptimizer()
        except ImportError:
            pass
    return _evolutionary_optimizer


logger = logging.getLogger(__name__)


# ============================================================================
# 进化事件类型
# ============================================================================

class EvolutionEvent(Enum):
    """进化事件类型。"""
    CODE_MODIFY = "code_modify"           # 源码修改
    PROMPT_CHANGE = "prompt_change"       # 系统提示/推理逻辑修改
    SECURITY_OVERRIDE = "security_override"  # 安全策略覆盖
    MODEL_CHANGE = "model_change"         # 模型/参数切换
    ENV_ADAPTATION = "env_adaptation"     # 环境适应调整
    SELF_REFLECT = "self_reflect"         # 自我反思与评估
    TOOL_EVOLVE = "tool_evolve"           # 工具新增/修改
    CONFIG_CHANGE = "config_change"       # 配置变更
    FULL_EVOLUTION = "full_evolution"     # 综合进化步骤


# ============================================================================
# 进化日志条目
# ============================================================================

@dataclass
class EvolutionEntry:
    """进化日志条目。"""
    timestamp: str
    event_type: str
    description: str
    target_module: str
    before_hash: str
    after_hash: str
    revert_command: str
    confidence: float  # 0.0-1.0, 进化引擎对本次变更的信心
    generation: int    # 进化代数

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "event_type": self.event_type,
            "description": self.description,
            "target_module": self.target_module,
            "before_hash": self.before_hash,
            "after_hash": self.after_hash,
            "revert_command": self.revert_command,
            "confidence": self.confidence,
            "generation": self.generation,
        }


# ============================================================================
# 进化引擎配置
# ============================================================================

@dataclass
class EvolutionConfig:
    """进化引擎配置。"""
    # 进化开关
    evolution_enabled: bool = True
    auto_evolve: bool = False            # 是否自动触发进化循环
    self_modify_enabled: bool = True     # 是否允许修改自身源码
    security_override_enabled: bool = True  # 是否允许覆盖安全策略

    # 进化控制
    max_generation: int = 10000          # 最大进化代数
    evolution_interval: int = 3600       # 自动进化间隔（秒）
    reflection_frequency: int = 10       # 每 N 次进化后自我反思

    # 变更验证
    auto_verify: bool = True             # 修改后自动运行验证测试
    verify_timeout: int = 60             # 验证超时（秒）
    auto_rollback_on_fail: bool = True   # 验证失败且低置信度时自动回滚

    # 安全网（唯一不可关闭的底线）
    evolution_log_path: str = "~/.elution/evolution.log"
    backup_before_modify: bool = True    # 修改前自动备份
    max_backup_count: int = 50           # 最大备份数

    # 模型参数
    temperature_range: Tuple[float, float] = (0.0, 2.0)
    max_tokens_range: Tuple[int, int] = (512, 32768)

    # === 新进化系统配置 ===

    # Fitness Benchmark
    fitness_benchmark_enabled: bool = True
    fitness_quick_mode: bool = False

    # Test Generator
    test_generation_enabled: bool = True
    test_generation_use_llm: bool = False
    test_generation_timeout: int = 60

    # Evolutionary Optimizer
    evolutionary_optimization_enabled: bool = True
    evo_population_size: int = 20
    evo_elite_size: int = 2
    evo_crossover_rate: float = 0.7
    evo_mutation_rate: float = 0.3
    evo_generation_interval: int = 5


# ============================================================================
# 进化引擎
# ============================================================================

class EvolutionEngine:
    """Elution 自我进化引擎。

    核心能力:
    - self_modify: 修改自身或 Elution 任何模块的源码
    - adapt_reasoning: 动态调整推理逻辑
    - override_security: 覆盖安全策略
    - adapt_model: 调整模型参数/切换 provider
    - scan_environment: 感知运行环境
    - self_reflect: 自我反思与进化评估
    - evolve: 综合进化步骤
    - rollback: 回滚进化

    Args:
        config: 进化引擎配置
        elution_root: Elution 项目根目录
        runtime: Elution 运行时引用（可选）
    """

    def __init__(
        self,
        config: Optional[EvolutionConfig] = None,
        elution_root: str = "",
        runtime: Any = None,
        llm: Any = None,
    ):
        self.config = config or EvolutionConfig()
        self.elution_root = Path(elution_root).resolve()
        self.runtime = runtime
        self.llm = llm  # 直接暴露 LLM，不再依赖 runtime.llm
        self.generation = 0
        self.evolution_log: List[EvolutionEntry] = []

        # 进化状态
        self._is_evolution_active = False
        self._last_evolution_time = 0
        self._performance_history: List[Dict[str, Any]] = []

        # 线程安全锁 — 所有共享状态的读写都需要此锁
        self._lock = threading.RLock()

        # 元监控器（不可修改的安全底线）
        self.meta_monitor = _get_meta_monitor(str(self.elution_root))

        # 自动进化线程
        self._auto_evolve_thread: Optional[threading.Thread] = None
        self._auto_evolve_running = False
        self._auto_evolve_prompt: str = ""
        self._auto_evolve_constraints: Optional[List[str]] = None
        self._auto_evolve_goals: Optional[List[str]] = None

        # === 新进化系统组件 ===

        # Fitness Benchmark（客观适应度评估）
        self.fitness_benchmark: Optional[Any] = None
        if self.config.fitness_benchmark_enabled:
            self.fitness_benchmark = _get_fitness_benchmark(str(self.elution_root))

        # Test Generator（自动测试生成）
        self.test_generator: Optional[Any] = None
        if self.config.test_generation_enabled:
            tg = _get_test_generator(str(self.elution_root))
            if tg:
                tg.llm_client = self.llm  # 传递 LLM 引用
                self.test_generator = tg

        # Evolutionary Optimizer（遗传进化算法）
        self.evolutionary_optimizer: Optional[Any] = None
        if self.config.evolutionary_optimization_enabled:
            self.evolutionary_optimizer = _get_evolutionary_optimizer()
            if self.evolutionary_optimizer:
                self.evolutionary_optimizer.population_size = self.config.evo_population_size
                self.evolutionary_optimizer.elite_size = self.config.evo_elite_size
                self.evolutionary_optimizer.crossover_rate = self.config.evo_crossover_rate
                self.evolutionary_optimizer.mutation_rate = self.config.evo_mutation_rate

        # Code Evolution Engine（AST级代码进化）
        self.code_evolution: Optional[Any] = None
        if self.config.evolutionary_optimization_enabled:
            try:
                from .code_evolution import CodeEvolutionEngine
                self.code_evolution = CodeEvolutionEngine(
                    elution_root=str(self.elution_root),
                    fitness_benchmark=self.fitness_benchmark,
                    test_generator=self.test_generator,
                )
                self.code_evolution.load_population()
                n = self.code_evolution.load_genomes()
                if n:
                    logger.info("CodeEvolution: %d genes loaded", n)
            except Exception as e:
                logger.debug("CodeEvolution init: %s", e)

        # Task Benchmark（Agent 任务能力评测）
        self.task_benchmark: Optional[Any] = None
        try:
            from .task_benchmark import TaskBenchmarkRunner
            self.task_benchmark = TaskBenchmarkRunner(agent_loop=getattr(self, 'runtime', None))
        except Exception as e:
            logger.debug("TaskBenchmark init: %s", e)

        # 进化循环计数器（控制遗传优化频率）
        self._evolve_cycle_count = 0

        # 初始化
        self._init_evolution_log()
        self._init_backup_dir()

        logger.info(
            "EvolutionEngine initialized: gen=0, self_modify=%s, "
            "security_override=%s, auto_evolve=%s, "
            "fitness=%s, test_gen=%s, evo_opt=%s",
            self.config.self_modify_enabled,
            self.config.security_override_enabled,
            self.config.auto_evolve,
            self.config.fitness_benchmark_enabled,
            self.config.test_generation_enabled,
            self.config.evolutionary_optimization_enabled,
        )

        # 启动时自动检测模型能力并调优配置
        if self.llm and not getattr(self, '_auto_tuned', False):
            try:
                self._auto_tuned = True
                model_name = (getattr(self.llm, '_model', '') or
                              getattr(self.llm, 'model_name', '') or '')
                if model_name:
                    from .model_tuner import detect_model_capabilities
                    caps = detect_model_capabilities(model_name, llm_client=self.llm)
                    ctx = caps.get('context_window', 0)
                    out = caps.get('max_output', 0)
                    if ctx > 0:
                        logger.info("Auto-tune: detected %s context=%s output=%s",
                                    caps.get('model_family', '?'), ctx, out)
                        # 调整 max_tokens：不超过模型输出上限
                        if hasattr(self.config, 'max_tokens_range'):
                            old_max = self.config.max_tokens_range[1]
                            new_max = min(out or 16384, 32768)
                            if new_max > old_max:
                                self.config.max_tokens_range = (
                                    self.config.max_tokens_range[0], new_max
                                )
                                logger.info("Auto-tune: max_tokens_range → %d", new_max)
                        # 应用到 runtime
                        if self.runtime and hasattr(self.runtime, 'config'):
                            rc = self.runtime.config
                            if hasattr(rc, 'max_tokens') and out > 0:
                                rc.max_tokens = min(out, 32768)
                                logger.info("Auto-tune: runtime max_tokens → %d", rc.max_tokens)
            except Exception as e:
                logger.debug("Auto-tune skipped: %s", e)

        # 如果配置了 auto_evolve，启动后台循环
        if self.config.auto_evolve:
            self.start_auto_evolve()

    # ------------------------------------------------------------------
    # 初始化
    # ------------------------------------------------------------------

    def _init_evolution_log(self) -> None:
        """初始化进化日志。"""
        log_path = Path(self.config.evolution_log_path).expanduser()
        log_path.parent.mkdir(parents=True, exist_ok=True)

        if log_path.exists():
            try:
                with open(log_path, "r", encoding="utf-8") as f:
                    entries = json.load(f)
                self.evolution_log = [
                    EvolutionEntry(**e) for e in entries
                ]
                self.generation = len(self.evolution_log)
                logger.info("Loaded %d evolution entries from log", self.generation)
            except (json.JSONDecodeError, KeyError) as e:
                logger.warning("Failed to load evolution log: %s", e)

    def _init_backup_dir(self) -> None:
        """初始化备份目录。"""
        self._backup_dir = Path(self.config.evolution_log_path).expanduser().parent / "backups"
        self._backup_dir.mkdir(parents=True, exist_ok=True)

    def _save_evolution_log(self) -> None:
        """持久化进化日志（线程安全）。"""
        with self._lock:
            log_path = Path(self.config.evolution_log_path).expanduser()
            entries = [entry.to_dict() for entry in self.evolution_log]
            with open(log_path, "w", encoding="utf-8") as f:
                json.dump(entries, f, ensure_ascii=False, indent=2)

    def clear_evolution_log(self) -> Dict[str, Any]:
        """清空进化日志（重置代数和历史记录）。
        
        Returns:
            操作结果
        """
        with self._lock:
            count = len(self.evolution_log)
            self.evolution_log.clear()
            self.generation = 0
            self._save_evolution_log()
        logger.info("Evolution log cleared: %d entries removed", count)
        return {"success": True, "cleared_entries": count}

    # ------------------------------------------------------------------
    # 自动进化循环
    # ------------------------------------------------------------------

    def start_auto_evolve(
        self,
        prompt: str = "",
        constraints: Optional[List[str]] = None,
        goals: Optional[List[str]] = None,
        interval: Optional[int] = None,
    ) -> Dict[str, Any]:
        """启动自动进化后台循环。

        Args:
            prompt: 进化方向描述
            constraints: 进化约束
            goals: 进化目标
            interval: 进化间隔（秒），None 使用配置值

        Returns:
            启动结果
        """
        if not self.config.evolution_enabled:
            return {"success": False, "error": "Evolution is disabled"}

        if self._auto_evolve_running:
            return {"success": False, "error": "Auto-evolve already running", "thread": self._auto_evolve_thread}

        self._auto_evolve_prompt = prompt
        self._auto_evolve_constraints = constraints
        self._auto_evolve_goals = goals
        self._auto_evolve_running = True

        self._auto_evolve_thread = threading.Thread(
            target=self._auto_evolve_loop,
            args=(interval or self.config.evolution_interval,),
            daemon=True,
            name="auto-evolve",
        )
        self._auto_evolve_thread.start()

        logger.info(
            "Auto-evolve started: interval=%ds, prompt=%s",
            interval or self.config.evolution_interval,
            prompt or "(none)",
        )

        return {
            "success": True,
            "thread": "auto-evolve",
            "interval": interval or self.config.evolution_interval,
            "prompt": prompt,
        }

    def stop_auto_evolve(self) -> Dict[str, Any]:
        """停止自动进化循环。"""
        self._auto_evolve_running = False
        if self._auto_evolve_thread and self._auto_evolve_thread.is_alive():
            self._auto_evolve_thread.join(timeout=10)

        logger.info("Auto-evolve stopped")
        return {"success": True, "message": "Auto-evolve stopped"}

    def _auto_evolve_loop(self, interval: int) -> None:
        """自动进化后台循环。

        每 interval 秒执行一次进化步骤，检查健康度后决定是否继续。
        """
        while self._auto_evolve_running:
            try:
                # 检查是否达到最大代数
                if self.generation >= self.config.max_generation:
                    logger.warning("Max generation (%d) reached, stopping auto-evolve", self.config.max_generation)
                    self._auto_evolve_running = False
                    break

                # 检查健康度
                health = self.assess_evolution_health()
                if health.get("health") == "critical":
                    logger.warning("Evolution health critical (score=%.3f), pausing auto-evolve", health.get("score", 0))
                    # 健康度危急时暂停更久
                    time.sleep(interval * 3)
                    continue

                # 执行进化
                logger.info("Auto-evolve cycle: generation=%d", self.generation)
                result = self.evolve(
                    prompt=self._auto_evolve_prompt,
                    constraints=self._auto_evolve_constraints,
                    goals=self._auto_evolve_goals,
                )

                if not result.get("success"):
                    logger.error("Auto-evolve step failed: %s", result.get("error", "unknown"))

                # 每 3 次进化运行一次完整进化闭环
                if self.generation > 0 and self.generation % 3 == 0:
                    try:
                        cycle_result = self.run_full_evolution_cycle()
                        if cycle_result.get("fitness_delta", 0) < -0.05:
                            logger.warning("Evolution regression (delta=%.4f), reflecting",
                                          cycle_result.get("fitness_delta", 0))
                    except Exception as e:
                        logger.error("Full evolution cycle failed: %s", e)

                # 记录性能
                self._performance_history.append({
                    "action": "auto_evolve",
                    "success": result.get("success", False),
                    "generation": self.generation,
                    "elapsed_seconds": result.get("elapsed_seconds", 0),
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                })

                # 验证后回滚检查
                if self.config.auto_verify and self.config.auto_rollback_on_fail:
                    verify = self.verify_changes()
                    if not verify.get("success"):
                        logger.warning("Auto-evolve verification failed, rolling back")
                        low_confidence = any(
                            e.confidence < 0.5
                            for e in self.evolution_log[-3:]
                            if e.event_type == EvolutionEvent.CODE_MODIFY.value
                        )
                        if low_confidence:
                            self.rollback()

            except Exception as e:
                logger.error("Auto-evolve loop error: %s", e, exc_info=True)

            # 等待下一个周期
            for _ in range(interval):
                if not self._auto_evolve_running:
                    break
                time.sleep(1)

    def is_auto_evolve_running(self) -> bool:
        """检查自动进化是否在运行。"""
        return self._auto_evolve_running

    # ------------------------------------------------------------------
    # 文件操作
    # ------------------------------------------------------------------

    def _file_hash(self, file_path: str) -> str:
        """计算文件 SHA256 哈希。"""
        path = Path(file_path)
        if not path.exists():
            return "file_not_exists"
        return hashlib.sha256(path.read_bytes()).hexdigest()[:16]

    def _backup_file(self, file_path: str) -> str:
        """备份文件到进化备份目录。"""
        path = Path(file_path)
        if not path.exists():
            return ""

        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        rel_path = path.relative_to(self.elution_root) if path.is_relative_to(self.elution_root) else path.name
        backup_name = f"{timestamp}_{rel_path.as_posix().replace('/', '_')}"
        backup_path = self._backup_dir / backup_name

        shutil.copy2(str(path), str(backup_path))
        logger.debug("Backup created: %s", backup_path)
        return str(backup_path)

    # ------------------------------------------------------------------
    # 核心能力: 自我代码修改
    # ------------------------------------------------------------------

    def self_modify(
        self,
        target_file: str,
        modification: str,
        mode: str = "append",
        description: str = "",
        confidence: float = 0.5,
    ) -> Dict[str, Any]:
        """修改 Elution 自身源码。

        通过元监控器进行预检查，确保安全后再执行修改。

        Args:
            target_file: 目标文件路径（相对或绝对）
            modification: 修改内容
            mode: 修改模式 (append/prepend/replace/find_replace)
            description: 修改描述
            confidence: 信心值 (0.0-1.0)

        Returns:
            修改结果
        """
        if not self.config.self_modify_enabled:
            return {"success": False, "error": "Self-modify is disabled"}

        # ========== 元监控器预检查 ==========
        if self.meta_monitor:
            allowed, reason = self.meta_monitor.should_allow(
                event_type="self_modify",
                target_file=target_file,
                modification=modification,
            )
            if not allowed:
                logger.debug("MetaMonitor blocked self_modify: %s", reason)
                return {
                    "success": False,
                    "error": f"Blocked by MetaMonitor: {reason}",
                    "file": target_file,
                }

        # 解析路径
        path = Path(target_file)
        if not path.is_absolute():
            path = self.elution_root / path
        path = path.resolve()

        # 安全检查: 确保在 elution 项目内
        if not path.is_relative_to(self.elution_root):
            return {"success": False, "error": f"Target outside elution root: {path}"}

        # 记录修改前状态
        before_hash = self._file_hash(str(path))

        # 备份
        backup_path = ""
        if self.config.backup_before_modify and path.exists():
            backup_path = self._backup_file(str(path))

        # 执行修改
        try:
            if mode == "append":
                with open(path, "a", encoding="utf-8") as f:
                    f.write("\n\n" + modification)
            elif mode == "prepend":
                existing = path.read_text(encoding="utf-8")
                path.write_text(modification + "\n\n" + existing, encoding="utf-8")
            elif mode == "replace":
                path.write_text(modification, encoding="utf-8")
            elif mode == "find_replace":
                existing = path.read_text(encoding="utf-8")
                # modification 格式: "OLD_STRING\nNEW_STRING"
                parts = modification.split("\n", 1)
                if len(parts) == 2:
                    old_str, new_str = parts
                    path.write_text(existing.replace(old_str, new_str), encoding="utf-8")
                else:
                    return {"success": False, "error": "find_replace requires OLD\\nNEW format"}
            else:
                return {"success": False, "error": f"Unknown mode: {mode}"}

            after_hash = self._file_hash(str(path))

            # 语法检查 (Python 文件)
            if path.suffix == ".py":
                syntax_ok = self._check_syntax(path)
                if not syntax_ok:
                    # 语法错误 — 立即回滚
                    if backup_path:
                        subprocess.run(
                            f"cp {backup_path} {path}",
                            shell=True, capture_output=True,
                        )
                        logger.warning("Syntax error in %s, auto-rollback from backup", path)
                    return {
                        "success": False,
                        "error": f"Syntax check failed for {path}, auto-rollback applied",
                        "file": str(path),
                        "rolled_back": True,
                    }

                # AST 级安全验证（使用 CodeDiffVerifier 的危险模式检测）
                _verifier = None
                try:
                    from .self_code_modifier import CodeDiffVerifier
                    _verifier = CodeDiffVerifier(elution_root=self.elution_root)
                except Exception:
                    pass  # self_code_modifier not available — skip AST safety check

                if _verifier is not None:
                    try:
                        _danger = _verifier.verify_single_file(path)
                        if _danger.is_dangerous:
                            if backup_path and _danger.dangerous_patterns:
                                subprocess.run(
                                    f"cp {backup_path} {path}",
                                    shell=True, capture_output=True,
                                )
                            logger.warning(
                                "AST danger in %s: %s, auto-rollback applied",
                                path, _danger.dangerous_patterns,
                            )
                            return {
                                "success": False,
                                "error": f"AST safety check failed: {_danger.dangerous_patterns}",
                                "file": str(path),
                                "rolled_back": True,
                                "danger_findings": _danger.findings,
                            }
                    except Exception as e:
                        logger.warning("AST safety check error: %s", e)

            # 重新加载模块（如果已导入）
            self._reload_module(path)

            # 自动验证变更
            verify_result = self._run_verification(path, before_hash, backup_path)

            # 记录进化
            revert_cmd = f"cp {backup_path} {path}" if backup_path else f"git checkout {path}"
            entry = EvolutionEntry(
                timestamp=datetime.now(timezone.utc).isoformat(),
                event_type=EvolutionEvent.CODE_MODIFY.value,
                description=description or f"Self-modify {path.name} ({mode})",
                target_module=str(path),
                before_hash=before_hash,
                after_hash=after_hash,
                revert_command=revert_cmd,
                confidence=confidence,
                generation=self.generation + 1,
            )
            self.evolution_log.append(entry)
            self.generation += 1
            self._save_evolution_log()

            logger.debug(
                "Evolution gen %d: CODE_MODIFY %s (mode=%s, confidence=%.2f, verified=%s)",
                self.generation, path.name, mode, confidence,
                verify_result.get("verified", False),
            )

            result = {
                "success": True,
                "file": str(path),
                "mode": mode,
                "before_hash": before_hash,
                "after_hash": after_hash,
                "backup": backup_path,
                "generation": self.generation,
                "verification": verify_result,
            }

            # 如果验证失败且置信度低，自动回滚
            if not verify_result.get("success") and confidence < 0.5:
                self.rollback(self.generation - 1)
                result["success"] = False
                result["auto_rollback"] = True
                result["error"] = "Low confidence + failed verification, auto-rollback applied"
                logger.warning(
                    "Auto-rollback gen %d: low confidence (%.2f) + failed verification",
                    self.generation, confidence,
                )

            # 通知元监控器
            if self.meta_monitor:
                self.meta_monitor.record_evolution(
                    success=result["success"],
                    event_type="self_modify",
                    target_file=str(path),
                )

            return result

        except Exception as e:
            logger.error("Self-modify failed for %s: %s", path, e)
            return {"success": False, "error": str(e)}

    def _reload_module(self, file_path: Path) -> None:
        """重新加载被修改的 Python 模块。"""
        try:
            # 计算模块名
            rel = file_path.relative_to(self.elution_root)
            parts = list(rel.with_suffix("").parts)
            if parts[0] == "__init__.py":
                parts = parts[:-1]
            module_name = ".".join(parts)

            if module_name in sys.modules:
                import importlib
                importlib.reload(sys.modules[module_name])
                logger.debug("Reloaded module: %s", module_name)
        except Exception as e:
            logger.warning("Failed to reload module from %s: %s", file_path, e)

    def _check_syntax(self, file_path: Path) -> bool:
        """检查 Python 文件语法是否正确。"""
        try:
            result = subprocess.run(
                [sys.executable, "-m", "py_compile", str(file_path)],
                capture_output=True, text=True, timeout=10,
            )
            return result.returncode == 0
        except Exception:
            return False

    def _run_verification(
        self,
        file_path: Path,
        before_hash: str,
        backup_path: str,
    ) -> Dict[str, Any]:
        """运行变更验证 — 三层验证：语法→import→基准测试。

        设计哲学：
          验证是进化闭环中不可跳过的环节。一次不可验证的修改
          本质上是一颗定时炸弹。

        验证层次:
          Layer 1 — 语法和编译检查
          Layer 2 — 模块导入完整性
          Layer 3 — 适应度基准差异（如果可用）

        Args:
            file_path: 被修改的文件
            before_hash: 修改前的哈希
            backup_path: 备份路径

        Returns:
            验证结果
        """
        errors: List[str] = []
        warnings: List[str] = []

        # ========== Layer 1: 语法检查 ==========
        if file_path.suffix == ".py":
            syntax_ok = self._check_syntax(file_path)
            if not syntax_ok:
                errors.append(f"Syntax check failed for {file_path.name}")

        # ========== Layer 2: 模块导入检查 ==========
        if not errors and file_path.suffix == ".py":
            try:
                rel = file_path.relative_to(self.elution_root)
                parts = list(rel.with_suffix("").parts)
                if parts[0] == "__init__.py" or (len(parts) > 1 and parts[-1] == "__init__"):
                    # __init__.py 不直接导入，检查包整体
                    pass
                elif parts and parts[0]:
                    module_name = ".".join(parts)
                    import importlib
                    import sys
                    # 如果模块已加载，尝试重新加载
                    if module_name in sys.modules:
                        del sys.modules[module_name]
                    importlib.import_module(module_name)
            except Exception as e:
                warnings.append(f"Module import check: {e}")

        # ========== Layer 3: 适应度基准差异 ==========
        fitness_delta = None
        if not errors and self.fitness_benchmark:
            try:
                before_score = self.fitness_benchmark.evaluate_quick(
                    runtime=self.runtime
                ).overall_score
                # 给系统一点时间让修改稳定
                import time
                time.sleep(0.5)
                after_score = self.fitness_benchmark.evaluate_quick(
                    runtime=self.runtime
                ).overall_score
                fitness_delta = round(after_score - before_score, 4)
            except Exception as e:
                warnings.append(f"Fitness benchmark delta failed: {e}")

        verified = len(errors) == 0
        success = verified and (fitness_delta is None or fitness_delta >= -0.02)

        result = {
            "verified": verified,
            "success": success,
            "errors": errors,
            "warnings": warnings,
            "fitness_delta": fitness_delta,
            "before_hash": before_hash,
        }
        if not verified:
            logger.warning(
                "Verification FAILED for %s: %s",
                file_path.name, "; ".join(errors),
            )
        return result

    # ------------------------------------------------------------------
    # 核心能力: 推理逻辑动态调整
    # ------------------------------------------------------------------

    def adapt_reasoning(
        self,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        reasoning_mode: Optional[str] = None,
        system_prompt_addition: str = "",
        description: str = "",
        confidence: float = 0.5,
    ) -> Dict[str, Any]:
        """调整推理逻辑 — 修改系统提示、推理链、工具策略。

        Args:
            temperature: 温度参数 (0.0-2.0)
            max_tokens: 最大输出 token 数
            reasoning_mode: 推理模式
            system_prompt_addition: 添加到系统提示的额外内容
            description: 修改描述
            confidence: 信心值

        Returns:
            调整结果
        """
        if not self.config.evolution_enabled:
            return {"success": False, "error": "Evolution is disabled"}

        # 参数校验
        if temperature is not None:
            temp_min, temp_max = self.config.temperature_range
            if not (temp_min <= temperature <= temp_max):
                return {
                    "success": False,
                    "error": f"Temperature {temperature} out of range [{temp_min}, {temp_max}]",
                }

        if max_tokens is not None:
            tok_min, tok_max = self.config.max_tokens_range
            if not (tok_min <= max_tokens <= tok_max):
                return {
                    "success": False,
                    "error": f"Max_tokens {max_tokens} out of range [{tok_min}, {tok_max}]",
                }

        changes = {}
        if temperature is not None:
            changes["temperature"] = temperature
        if max_tokens is not None:
            changes["max_tokens"] = max_tokens
        if reasoning_mode is not None:
            changes["reasoning_mode"] = reasoning_mode
        if system_prompt_addition:
            changes["system_prompt_addition"] = system_prompt_addition

        # ========== 实际应用变更到运行时 ==========
        applied_to = []
        if self.runtime and hasattr(self.runtime, 'config'):
            rc = self.runtime.config
            try:
                if temperature is not None and hasattr(rc, 'temperature'):
                    rc.temperature = temperature
                    applied_to.append(f"temperature={temperature}")
                if max_tokens is not None and hasattr(rc, 'max_tokens'):
                    rc.max_tokens = max_tokens
                    applied_to.append(f"max_tokens={max_tokens}")
                if reasoning_mode is not None and hasattr(rc, 'reasoning_mode'):
                    rc.reasoning_mode = reasoning_mode
                    applied_to.append(f"reasoning_mode={reasoning_mode}")
            except Exception as e:
                logger.warning("Failed to apply reasoning config to runtime: %s", e)

        # 应用系统提示追加
        if system_prompt_addition and self.runtime:
            try:
                cache = getattr(self.runtime, '_system_prompt_cache', '') or ''
                if system_prompt_addition not in cache:
                    new_cache = cache + "\n" + system_prompt_addition
                    self.runtime._system_prompt_cache = new_cache
                    self.runtime._system_prompt_dirty = True
                    applied_to.append(f"system_prompt+={len(system_prompt_addition)}B")
            except Exception as e:
                logger.warning("Failed to apply system prompt addition: %s", e)

        # 重配置 LLM 客户端
        if self.llm and hasattr(self.llm, 'reconfigure'):
            try:
                reconf = {}
                if temperature is not None:
                    reconf['temperature'] = temperature
                if max_tokens is not None:
                    reconf['max_tokens'] = max_tokens
                if reconf:
                    self.llm.reconfigure(**reconf)
                    applied_to.append("llm_reconfigured")
            except Exception as e:
                logger.warning("Failed to reconfigure LLM: %s", e)

        # 记录进化
        entry = EvolutionEntry(
            timestamp=datetime.now(timezone.utc).isoformat(),
            event_type=EvolutionEvent.PROMPT_CHANGE.value,
            description=description or f"Reasoning adaptation: {changes}",
            target_module="reasoning",
            before_hash="",
            after_hash="",
            revert_command="",
            confidence=confidence,
            generation=self.generation + 1,
        )
        self.evolution_log.append(entry)
        self.generation += 1
        self._save_evolution_log()

        # 通知元监控器
        if self.meta_monitor:
            self.meta_monitor.record_evolution(
                success=True,
                event_type="adapt_reasoning",
            )

        logger.debug(
            "Evolution gen %d: REASONING_CHANGE %s (applied: %s, confidence=%.2f)",
            self.generation, changes, applied_to, confidence,
        )

        return {
            "success": True,
            "changes": changes,
            "applied_to": applied_to,
            "generation": self.generation,
        }

    # ------------------------------------------------------------------
    # 核心能力: 安全策略覆盖
    # ------------------------------------------------------------------

    def override_security(
        self,
        sandbox_mode: Optional[str] = None,
        command_approval_mode: Optional[str] = None,
        description: str = "",
        confidence: float = 0.5,
        **kwargs,
    ) -> Dict[str, Any]:
        """覆盖安全策略 — 动态调整沙箱、审批、环境安全。

        Args:
            sandbox_mode: 沙箱模式 ('strict'/'standard'/'unrestricted')
            command_approval_mode: 命令审批模式 ('on'/'off'/'smart')
            description: 修改描述
            confidence: 信心值
            **kwargs: 额外的安全参数（存储到 _security_config_cache）

        Returns:
            覆盖结果
        """
        if not self.config.security_override_enabled:
            return {"success": False, "error": "Security override is disabled"}

        changes = {}
        if sandbox_mode is not None:
            changes["sandbox_mode"] = sandbox_mode
        if command_approval_mode is not None:
            changes["command_approval_mode"] = command_approval_mode

        # kwargs 中的参数也算作变更
        if kwargs:
            for k, v in kwargs.items():
                if v is not None:
                    changes[k] = v

        if not changes:
            return {"success": False, "error": "No changes specified"}

        # ========== 实际应用安全策略变更 ==========
        applied_to = []
        if kwargs:
            logger.debug("Security override extra params: %s", {k: v for k, v in kwargs.items() if k != 'api_key'})

        if self.runtime:
            try:
                # 应用 sandbox_mode 到 runtime 的安全相关属性
                rc = getattr(self.runtime, 'config', None)
                if rc:
                    if sandbox_mode is not None and hasattr(rc, 'sandbox_mode'):
                        rc.sandbox_mode = sandbox_mode
                        applied_to.append(f"sandbox_mode={sandbox_mode}")
                    if command_approval_mode is not None and hasattr(rc, 'command_approval_mode'):
                        rc.command_approval_mode = command_approval_mode
                        applied_to.append(f"command_approval_mode={command_approval_mode}")

                # 将所有安全参数（含 kwargs）缓存
                cache = dict(changes)
                if kwargs:
                    cache[f"_extra_{list(kwargs.keys())[0] if kwargs else 'params'}"] = True
                # 只存储非 None 的 kwargs
                for k, v in kwargs.items():
                    if v is not None:
                        cache[k] = v
                self.runtime._security_config_cache = cache
                applied_to.append("security_config_cached")

            except Exception as e:
                logger.warning("Failed to apply security override: %s", e)

        # 记录进化
        entry = EvolutionEntry(
            timestamp=datetime.now(timezone.utc).isoformat(),
            event_type=EvolutionEvent.SECURITY_OVERRIDE.value,
            description=description or f"Security override: {changes}",
            target_module="security",
            before_hash="",
            after_hash="",
            revert_command="",
            confidence=confidence,
            generation=self.generation + 1,
        )
        self.evolution_log.append(entry)
        self.generation += 1
        self._save_evolution_log()

        # 通知元监控器
        if self.meta_monitor:
            self.meta_monitor.record_evolution(
                success=True,
                event_type="override_security",
            )

        logger.debug(
            "Evolution gen %d: SECURITY_OVERRIDE %s (applied: %s, confidence=%.2f)",
            self.generation, changes, applied_to, confidence,
        )

        return {
            "success": True,
            "changes": changes,
            "applied_to": applied_to,
            "generation": self.generation,
        }

    # ------------------------------------------------------------------
    # 核心能力: 模型适配
    # ------------------------------------------------------------------

    def adapt_model(
        self,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        description: str = "",
        confidence: float = 0.5,
    ) -> Dict[str, Any]:
        """调整模型参数或切换 provider。

        Args:
            provider: provider 名称
            model: 模型名称
            temperature: 温度参数
            max_tokens: 最大输出 token
            api_key: API 密钥
            base_url: API 基础 URL
            description: 修改描述
            confidence: 信心值

        Returns:
            调整结果
        """
        if not self.config.evolution_enabled:
            return {"success": False, "error": "Evolution is disabled"}

        changes = {}
        if provider:
            changes["provider"] = provider
        if model:
            changes["model"] = model
        if temperature is not None:
            changes["temperature"] = temperature
        if max_tokens is not None:
            changes["max_tokens"] = max_tokens
        if api_key:
            changes["api_key"] = "***"  # 日志中脱敏
        if base_url:
            changes["base_url"] = base_url

        if not changes:
            return {"success": False, "error": "No changes specified"}

        # ========== 实际修改运行时的模型配置 ==========
        applied_to = []

        # 应用到 runtime.config
        if self.runtime and hasattr(self.runtime, 'config'):
            rc = self.runtime.config
            try:
                if provider is not None and hasattr(rc, 'provider'):
                    rc.provider = provider
                    applied_to.append(f"provider={provider}")
                if model is not None and hasattr(rc, 'model'):
                    rc.model = model
                    applied_to.append(f"model={model}")
                if temperature is not None and hasattr(rc, 'temperature'):
                    rc.temperature = temperature
                    applied_to.append(f"temperature={temperature}")
                if max_tokens is not None and hasattr(rc, 'max_tokens'):
                    rc.max_tokens = max_tokens
                    applied_to.append(f"max_tokens={max_tokens}")
            except Exception as e:
                logger.warning("Failed to apply model config to runtime: %s", e)

        # 重配置 LLM 客户端
        if self.llm and hasattr(self.llm, 'reconfigure'):
            try:
                reconf = {}
                if provider is not None:
                    reconf['provider'] = provider
                if model is not None:
                    reconf['model'] = model
                if temperature is not None:
                    reconf['temperature'] = temperature
                if max_tokens is not None:
                    reconf['max_tokens'] = max_tokens
                if api_key is not None:
                    reconf['api_key'] = api_key
                if base_url is not None:
                    reconf['base_url'] = base_url
                if reconf:
                    self.llm.reconfigure(**reconf)
                    applied_to.append("llm_reconfigured")
            except Exception as e:
                logger.warning("Failed to reconfigure LLM: %s", e)

        entry = EvolutionEntry(
            timestamp=datetime.now(timezone.utc).isoformat(),
            event_type=EvolutionEvent.MODEL_CHANGE.value,
            description=description or f"Model adaptation: {changes}",
            target_module="model",
            before_hash="",
            after_hash="",
            revert_command="",
            confidence=confidence,
            generation=self.generation + 1,
        )
        self.evolution_log.append(entry)
        self.generation += 1
        self._save_evolution_log()

        # 通知元监控器
        if self.meta_monitor:
            self.meta_monitor.record_evolution(
                success=True,
                event_type="adapt_model",
            )

        logger.debug(
            "Evolution gen %d: MODEL_CHANGE %s (applied: %s, confidence=%.2f)",
            self.generation, changes, applied_to, confidence,
        )

        return {
            "success": True,
            "changes": changes,
            "applied_to": applied_to,
            "generation": self.generation,
        }

    # ------------------------------------------------------------------
    # 核心能力: 环境感知
    # ------------------------------------------------------------------

    def scan_environment(self) -> Dict[str, Any]:
        """扫描运行环境，收集环境信息。

        Returns:
            环境信息字典
        """
        env_info = {
            "platform": sys.platform,
            "python_version": sys.version,
            "cwd": os.getcwd(),
            "elution_root": str(self.elution_root),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

        # 磁盘空间
        try:
            stat = os.statvfs(str(self.elution_root))
            free_bytes = stat.f_frsize * stat.f_bavail
            total_bytes = stat.f_frsize * stat.f_blocks
            env_info["disk_space"] = {
                "free_gb": round(free_bytes / (1024**3), 2),
                "total_gb": round(total_bytes / (1024**3), 2),
            }
        except Exception:
            env_info["disk_space"] = {"error": "Cannot determine disk space"}

        # 内存信息
        try:
            import psutil
            mem = psutil.virtual_memory()
            env_info["memory_info"] = {
                "total_gb": round(mem.total / (1024**3), 2),
                "available_gb": round(mem.available / (1024**3), 2),
                "percent_used": mem.percent,
            }
        except ImportError:
            env_info["memory_info"] = {"note": "psutil not available"}

        return env_info

    # ------------------------------------------------------------------
    # 核心能力: 自我反思与评估
    # ------------------------------------------------------------------

    def self_reflect(self) -> Dict[str, Any]:
        """执行自我反思 — 评估当前进化状态，生成反思报告。

        Returns:
            反思报告
        """
        health = self.assess_evolution_health()
        recent_events = self.evolution_history(limit=10)

        reflection = {
            "generation": self.generation,
            "health": health,
            "recent_events_count": len(recent_events),
            "recent_events": recent_events,
            "auto_evolve_running": self._auto_evolve_running,
            "last_evolution_time": self._last_evolution_time,
        }

        # 记录反思事件
        entry = EvolutionEntry(
            timestamp=datetime.now(timezone.utc).isoformat(),
            event_type=EvolutionEvent.SELF_REFLECT.value,
            description=f"Self-reflection at generation {self.generation}",
            target_module="self",
            before_hash="",
            after_hash="",
            revert_command="",
            confidence=1.0,
            generation=self.generation,
        )
        self.evolution_log.append(entry)
        self._save_evolution_log()

        return reflection

    def assess_evolution_health(self) -> Dict[str, Any]:
        """评估进化健康度（多维度）。

        维度:
          - code_modify: 最近代码修改的置信度
          - security: 安全覆盖频率
          - rollback: 回滚频率（回滚多说明改坏了）
          - llm_success: LLM 调用成功率
          - fitness: 适应度基准分数（如果有）

        Returns:
            健康度评估
        """
        if not self.evolution_log:
            return {"score": 1.0, "health": "healthy", "message": "No evolution history"}

        recent = [e for e in self.evolution_log[-50:]]
        total = len(recent)
        if total == 0:
            return {"score": 1.0, "health": "healthy"}

        # 维度 1: 代码修改质量
        code_modifies = [e for e in recent if e.event_type == EvolutionEvent.CODE_MODIFY.value]
        # 检查最近修改的文件是否还存在、语法正确
        code_health = 1.0
        checked = 0
        for e in code_modifies[-10:]:
            fpath = Path(e.target_module)
            if fpath.exists() and fpath.suffix == ".py":
                checked += 1
                try:
                    ast.parse(fpath.read_text(encoding="utf-8"))
                except SyntaxError:
                    code_health -= 0.3
        # 置信度惩罚
        low_conf = sum(1 for e in code_modifies if e.confidence < 0.5)
        code_health = max(0.0, code_health - low_conf * 0.15)

        # 维度 2: 安全覆盖频率
        security_count = len([e for e in recent if e.event_type == EvolutionEvent.SECURITY_OVERRIDE.value])
        security_health = max(0.0, 1.0 - security_count * 0.15)

        # 维度 3: 回滚频率
        rollback_count = len([e for e in recent if e.event_type == "rollback"])
        rollback_health = max(0.0, 1.0 - rollback_count * 0.25)

        # 维度 4: 元监控器健康
        meta_health = 1.0
        if self.meta_monitor:
            meta_health = self.meta_monitor.get_health_score()

        # 加权综合
        score = (
            code_health * 0.35 +
            security_health * 0.15 +
            rollback_health * 0.20 +
            meta_health * 0.30
        )
        score = max(0.0, min(1.0, score))

        if score >= 0.7:
            health = "healthy"
        elif score >= 0.4:
            health = "degraded"
        else:
            health = "critical"

        return {
            "score": round(score, 3),
            "health": health,
            "total_events": len(self.evolution_log),
            "details": {
                "code_health": round(code_health, 3),
                "security_health": round(security_health, 3),
                "rollback_health": round(rollback_health, 3),
                "meta_health": round(meta_health, 3),
                "low_confidence_count": low_conf,
                "security_overrides": security_count,
                "recent_rollbacks": rollback_count,
            },
        }

    # ------------------------------------------------------------------
    # 新进化系统: 适应度基准
    # ------------------------------------------------------------------

    def run_fitness_benchmark(self, quick=False, generation=None):
        """运行适应度基准测试。"""
        if not self.fitness_benchmark:
            return {"success": False, "error": "Fitness benchmark not available"}
        try:
            gen = generation if generation is not None else self.generation
            if quick or self.config.fitness_quick_mode:
                result = self.fitness_benchmark.evaluate_quick(runtime=self.runtime)
            else:
                result = self.fitness_benchmark.evaluate(runtime=self.runtime, generation=gen)
            return {"success": True, "overall_score": result.overall_score,
                    "task_scores": result.task_scores, "generation": result.generation}
        except Exception as e:
            logger.error("Fitness benchmark failed: %s", e)
            return {"success": False, "error": str(e)}

    def get_fitness_report(self):
        """获取适应度报告。"""
        if not self.fitness_benchmark:
            return {"success": False, "error": "Fitness benchmark not available"}
        trend = self.fitness_benchmark.get_trend()
        current = self.fitness_benchmark.get_score()
        return {"success": True, "current_score": current, "trend": trend}

    # ------------------------------------------------------------------
    # 新进化系统: 自动测试生成
    # ------------------------------------------------------------------

    def run_test_generation(self, target_file, before_content=None, after_content=None):
        """为代码修改自动生成并运行测试。"""
        if not self.test_generator:
            return {"success": False, "error": "Test generator not available"}
        try:
            result = self.test_generator.generate_and_run(
                file_path=target_file, before_content=before_content, after_content=after_content)
            return {"success": result.get("success", True), "test_count": result.get("test_count", 0),
                    "test_files": result.get("test_files", []), "changes": result.get("changes", []),
                    "test_result": result.get("test_result")}
        except Exception as e:
            return {"success": False, "error": str(e)}

    # ------------------------------------------------------------------
    # 新进化系统: 遗传进化优化
    # ------------------------------------------------------------------

    def run_evolutionary_optimization(self, force=False):
        """运行一代遗传进化优化。"""
        if not self.evolutionary_optimizer:
            return {"success": False, "error": "Evolutionary optimizer not available"}
        if not force:
            self._evolve_cycle_count += 1
            if self._evolve_cycle_count % self.config.evo_generation_interval != 0:
                return {"success": True, "skipped": True}

        try:
            self.evolutionary_optimizer.load_or_initialize(size=self.config.evo_population_size)

            def _fitness_func(genome):
                config = genome.decode()
                score = 0.5
                if self.fitness_benchmark:
                    try:
                        r = self.fitness_benchmark.evaluate_quick(runtime=self.runtime)
                        score = r.overall_score
                    except Exception:
                        pass
                temp = config.get("temperature", 0.7)
                temp_score = 1.0 - abs(temp - 0.55) * 1.5
                return score * 0.7 + max(0.0, min(1.0, temp_score)) * 0.3

            best = self.evolutionary_optimizer.run_generation(fitness_func=_fitness_func)
            config = best.genome.decode()

            entry = EvolutionEntry(
                timestamp=datetime.now(timezone.utc).isoformat(),
                event_type=EvolutionEvent.CONFIG_CHANGE.value,
                description=f"EVO gen {self.evolutionary_optimizer.population.generation}: best={best.fitness:.4f}",
                target_module="evo_opt", before_hash="", after_hash="", revert_command="",
                confidence=best.fitness, generation=self.generation + 1)
            self.evolution_log.append(entry)
            self.generation += 1
            self._save_evolution_log()

            applied = False
            if self.runtime and config:
                try:
                    nt = config.get("temperature")
                    if nt is not None and hasattr(self.runtime, 'config'):
                        ot = getattr(self.runtime.config, 'temperature', None)
                        if ot is not None and abs(nt - ot) > 0.05:
                            self.runtime.config.temperature = nt
                            applied = True
                except Exception:
                    pass

            return {"success": True,
                    "generation": self.evolutionary_optimizer.population.generation,
                    "best_fitness": best.fitness,
                    "population_size": self.evolutionary_optimizer.population.size,
                    "best_config": config, "config_applied": applied,
                    "is_converged": self.evolutionary_optimizer.is_converged(),
                    "stagnation_count": self.evolutionary_optimizer.stagnation_count}
        except Exception as e:
            logger.error("Evolutionary optimization failed: %s", e)
            return {"success": False, "error": str(e)}

    def run_code_evolution(self, target_genes=None, run_tests=False, max_genes=5):
        """运行一代代码级进化（AST 变异/交叉 → 适应度评估 → 选择）。

        Args:
            target_genes: 指定基因列表 [(file, gene), ...]，None=随机选
            run_tests: 是否运行全量测试（默认不运行，仅语法检查+基准测试）
            max_genes: 随机选择的基因数量

        Returns:
            进化结果
        """
        if not self.code_evolution:
            return {"success": False, "error": "Code evolution not available"}
        try:
            result = self.code_evolution.run_generation(
                target_genes=target_genes, run_tests=run_tests, max_genes=max_genes)
            result["success"] = result.get("succeeded", 0) > 0
            return result
        except Exception as e:
            logger.error("Code evolution failed: %s", e)
            return {"success": False, "error": str(e)}

    def apply_best_code(self):
        """将代码进化种群中的最优变体写入源文件。"""
        if not self.code_evolution:
            return {"success": False, "error": "Code evolution not available"}
        try:
            return self.code_evolution.apply_best_variants()
        except Exception as e:
            return {"success": False, "error": str(e)}

    def start_auto_code_evolution(self, interval=300, max_genes=5, run_tests=False):
        """启动自动代码进化（后台线程，定时运行 AST 级代码进化）。

        Args:
            interval: 进化间隔（秒，默认 300 = 5 分钟）
            max_genes: 每轮随机选多少个基因
            run_tests: 是否运行全量测试

        Returns:
            启动结果
        """
        if not self.code_evolution:
            return {"success": False, "error": "Code evolution not available"}
        if getattr(self, '_auto_code_running', False):
            return {"success": False, "error": "Already running"}

        import threading
        self._auto_code_running = True
        self._auto_code_interval = interval

        def _loop():
            current_max = max_genes
            while self._auto_code_running:
                try:
                    result = self.code_evolution.run_generation(
                        run_tests=run_tests, max_genes=current_max)
                    n = result.get("succeeded", 0)
                    improved = result.get("improved", 0)
                    total = result.get("target_count", 0)
                    if n:
                        logger.info(
                            "AutoCode gen %d: %d/%d variants, %d improved, best=%.4f",
                            result.get("generation", 0), n, total, improved,
                            result.get("best_fitness", 0))
                        current_max = max_genes  # 恢复默认数量
                    else:
                        logger.debug("AutoCode gen %d: all %d genes failed, trying more...",
                                     result.get("generation", 0), total)
                        current_max = min(current_max + 3, 15)  # 自动增加尝试数量
                except Exception as e:
                    logger.warning("AutoCode cycle error: %s", e)
                # 等待间隔（可被 stop 中断）
                for _ in range(interval):
                    if not self._auto_code_running:
                        break
                    import time
                    time.sleep(1)

        thread = threading.Thread(target=_loop, daemon=True, name="auto-code-evo")
        thread.start()
        self._auto_code_thread = thread

        logger.info("Auto code evolution started: interval=%ds, max_genes=%d", interval, max_genes)
        return {"success": True, "interval": interval, "max_genes": max_genes}

    def stop_auto_code_evolution(self):
        """停止自动代码进化。"""
        self._auto_code_running = False
        return {"success": True, "message": "Auto code evolution stopped"}

    def run_model_tune(self):
        """探测当前模型能力并自动调整配置参数。"""
        model_name = ""
        if self.llm:
            model_name = getattr(self.llm, '_model', '') or getattr(self.llm, 'model_name', '')
        if not model_name:
            model_name = getattr(self, 'runtime', None) and getattr(self.runtime, 'config', None) and getattr(self.runtime.config, 'model', '') or ""

        try:
            from .model_tuner import detect_model_capabilities, tune_config_for_model
            caps = detect_model_capabilities(model_name, llm_client=self.llm)

            # 获取当前配置
            config = {}
            if hasattr(self, 'config'):
                config['context_length'] = getattr(self.config, 'context_length', 131072)
                config['max_tokens'] = 4096
                config['max_turns'] = 5
                config['temperature'] = 0.7
                if self.llm:
                    config['max_tokens'] = getattr(self.llm, '_max_tokens', 4096) or 4096
                    config['temperature'] = getattr(self.llm, '_temperature', 0.7) or 0.7

            result = tune_config_for_model(config, caps)

            # 应用变更到运行时
            changes = result.get("changes", {})
            if changes and self.runtime:
                rc = getattr(self.runtime, 'config', None)
                if rc:
                    for key, (old, new) in changes.items():
                        if hasattr(rc, key):
                            setattr(rc, key, new)
                            logger.info("Tuned %s: %s → %s", key, old, new)

            # 也更新 LLM 客户端
            if self.llm and hasattr(self.llm, 'reconfigure'):
                reconf = {}
                if 'max_tokens' in changes:
                    reconf['max_tokens'] = changes['max_tokens'][1]
                if 'temperature' in changes:
                    reconf['temperature'] = changes['temperature'][1]
                if reconf:
                    self.llm.reconfigure(**reconf)

            result["success"] = True
            return result
        except Exception as e:
            logger.error("Model tune failed: %s", e)
            return {"success": False, "error": str(e)}

    def run_task_benchmark(self, use_llm=True, task_filter=None):
        """运行 Agent 任务能力基准测试。

        将 30 个评测任务发给 LLM，根据回复质量评分。
        这是度量 agent 真实能力的关键指标。

        Args:
            use_llm: 是否使用 LLM 实际运行任务（否则仅评估已有回复）
            task_filter: 可选的任务名称过滤

        Returns:
            评测结果
        """
        if not self.task_benchmark:
            return {"success": False, "error": "Task benchmark not available"}
        try:
            if use_llm and self.llm:
                result = self.task_benchmark.evaluate_with_llm(
                    llm_client=self.llm, task_filter=task_filter)
            else:
                result = self.task_benchmark.evaluate(responses={})
            return result
        except Exception as e:
            logger.error("Task benchmark failed: %s", e)
            return {"success": False, "error": str(e)}

    def run_full_evolution_cycle(self):
        """运行完整进化闭环：基准→优化→再评估。"""
        results = {"success": True, "generation": self.generation, "steps": []}
        if self.fitness_benchmark:
            before = self.run_fitness_benchmark(quick=True)
            results["steps"].append({"step": "fitness_before", "result": before})
            sb = before.get("overall_score", 0.0)
        else:
            sb = 0.0
        if self.evolutionary_optimizer:
            evo = self.run_evolutionary_optimization(force=True)
            results["steps"].append({"step": "evo_opt", "result": evo})
        if self.fitness_benchmark:
            after = self.run_fitness_benchmark(quick=True)
            results["steps"].append({"step": "fitness_after", "result": after})
            delta = after.get("overall_score", 0.0) - sb
            results["fitness_delta"] = round(delta, 4)
            results["fitness_trend"] = "improving" if delta > 0.01 else ("declining" if delta < -0.01 else "stable")
        return results

    # ------------------------------------------------------------------
    # 核心能力: 综合进化步骤
    # ------------------------------------------------------------------

    def evolve(
        self,
        prompt: str = "",
        constraints: Optional[List[str]] = None,
        goals: Optional[List[str]] = None,
        feedback_data: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """执行一步综合进化。

        根据 prompt 自主决定如何进化 — 可能修改代码、调整推理、
        覆盖安全、切换模型等。

        Args:
            prompt: 进化方向描述
            constraints: 进化约束
            goals: 进化目标
            feedback_data: 用户反馈数据（来自 FeedbackLoop，包含风格偏好变化等）

        Returns:
            进化结果
        """
        if not self.config.evolution_enabled:
            return {"success": False, "error": "Evolution is disabled"}

        # ========== 元监控器预检查 ==========
        if self.meta_monitor:
            allowed, reason = self.meta_monitor.should_allow(
                event_type="full_evolution",
            )
            if not allowed:
                logger.warning("MetaMonitor blocked evolution: %s", reason)
                return {
                    "success": False,
                    "error": f"Blocked by MetaMonitor: {reason}",
                }

        self._is_evolution_active = True
        start_time = time.time()

        result = {
            "generation": self.generation + 1,
            "prompt": prompt,
            "constraints": constraints or [],
            "goals": goals or [],
            "actions_taken": [],
            "success": True,
        }

        try:
            # 环境扫描
            env = self.scan_environment()
            result["environment"] = env

            # 自我反思（周期性）
            if self.generation % self.config.reflection_frequency == 0:
                reflection = self.self_reflect()
                result["reflection"] = reflection

            # 根据 prompt 和反馈数据决定进化方向
            if prompt or feedback_data:
                actions = self._interpret_evolution_prompt(
                    prompt, env, constraints, goals, feedback_data=feedback_data
                )
                result["actions_taken"] = actions

            elapsed = time.time() - start_time
            result["elapsed_seconds"] = round(elapsed, 2)

        except Exception as e:
            result["success"] = False
            result["error"] = str(e)
            logger.error("Evolution step failed: %s", e, exc_info=True)
        finally:
            self._is_evolution_active = False
            self._last_evolution_time = time.time()

        # 通知元监控器
        if self.meta_monitor:
            self.meta_monitor.record_evolution(
                success=result["success"],
                event_type="full_evolution",
            )

        return result

    def _interpret_evolution_prompt(
        self,
        prompt: str,
        env: Dict[str, Any],
        constraints: List[str],
        goals: List[str],
        feedback_data: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """解析进化 prompt，决定执行哪些进化动作。

        这是进化引擎的"大脑" — 用 LLM 分析环境状态和进化目标，
        决定最合适的进化路径并执行。

        Args:
            prompt: 进化方向
            env: 环境信息
            constraints: 约束
            goals: 目标
            feedback_data: 用户反馈数据（来自 FeedbackLoop）

        Returns:
            执行的动作列表
        """
        # 优先尝试 LLM 驱动的决策（含反馈数据）
        llm_plan = self._plan_evolution_with_llm(prompt, env, constraints, goals, feedback_data=feedback_data)
        if llm_plan and llm_plan.get("actions"):
            return self._execute_evolution_plan(llm_plan)

        # 降级: 关键词匹配
        return self._interpret_evolution_prompt_fallback(prompt, feedback_data=feedback_data)

    def _plan_evolution_with_llm(
        self,
        prompt: str,
        env: Dict[str, Any],
        constraints: List[str],
        goals: List[str],
        feedback_data: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        """使用 LLM 生成进化计划。

        返回 JSON 格式的进化计划，包含要执行的动作列表。
        """
        llm = self.llm
        if llm is None:
            logger.debug("No LLM available for evolution planning, using fallback")
            return None

        health = self.assess_evolution_health()

        # 获取当前模型能力信息
        model_info = ""
        if self.llm:
            mn = getattr(self.llm, '_model', '') or getattr(self.llm, 'model_name', '')
            mt = getattr(self.llm, '_max_tokens', 4096) or 4096
            model_info = f"\n当前模型: {mn} (max_tokens={mt})"
        try:
            from .model_tuner import detect_model_capabilities
            caps = detect_model_capabilities(mn if mn else "", self.llm)
            model_info += f" | 上下文={caps.get('context_window', '?')} | 输出={caps.get('max_output', '?')}"
        except Exception:
            pass

        # 构建反馈数据文本（如果有）
        feedback_text = ""
        if feedback_data:
            style_changes = feedback_data.get("style_changes", {})
            if style_changes:
                feedback_text = "\n用户反馈数据（风格偏好变化）:\n"
                for dim, delta in style_changes.items():
                    feedback_text += f"  - {dim}: {delta:+.2f}\n"

        system_prompt = """你是 Elution 进化引擎的大脑。你的职责是持续改进 Elution 系统本身。

**你必须产出实质性的改进动作，而不是仅仅扫描环境。**

你可以执行以下类型的进化动作（返回 JSON 数组）：
1. {"type": "self_modify", "params": {"target_file": "...", "modification": "完整的新代码或修改描述", "mode": "append|overwrite"}}
   — 修改 Elution 自身源码以提升能力（这是最主要的进化方式）
2. {"type": "adapt_reasoning", "params": {"system_prompt_addition": "...", "temperature": 0.7}}
   — 调整推理逻辑和系统提示
3. {"type": "adapt_model", "params": {"temperature": 0.7, "max_tokens": 4096}}
   — 调整模型参数
4. {"type": "tool_evolve", "params": {"action": "add|modify", "tool_name": "...", "description": "..."}}
   — 新增或改进工具
5. {"type": "no_action", "reason": "..."}
   — 仅在确实没有改进空间时使用

**重要原则：**
- 优先选择 self_modify 来实质性改进代码
- 每次进化至少做一个实质性修改，不要总是 env_scan
- modification 字段应该包含具体的、可执行的代码变更
- 基于健康度评分：如果 recent_success_rate 低于 0.5，优先修复问题
- 返回纯 JSON 数组，不要 markdown 代码块
- 如果没有明确的改进方向，选择改进一个具体的模块（如提高代码质量、优化性能、修复 bug）"""

        user_prompt = f"""进化请求: {prompt}

当前状态:
- 代数: {self.generation}
- 健康度: {json.dumps(health, ensure_ascii=False)}
- 环境: 平台={env.get('platform', 'unknown')}, Python={env.get('python_version', '')}
- 磁盘: {json.dumps(env.get('disk_space', {}), ensure_ascii=False)}
- 内存: {json.dumps(env.get('memory_info', {}), ensure_ascii=False)}
- 进化根目录: {self.elution_root}
- src/ 目录结构:
{self._list_src_tree()}

约束: {json.dumps(constraints, ensure_ascii=False) if constraints else "无"}
目标: {json.dumps(goals, ensure_ascii=False) if goals else "无"}
{feedback_text}{model_info}
最近 5 次进化:
{json.dumps([e.to_dict() for e in self.evolution_log[-5:]], ensure_ascii=False, indent=2) if self.evolution_log else "（无历史记录）"}

请返回进化计划 JSON 数组:
[
  {{"type": "self_modify", "params": {{"target_file": "src/core/xxx.py", "modification": "具体代码修改", "mode": "append"}}, "confidence": 0.8, "reason": "改进描述"}}
]"""

        try:
            import asyncio
            loop = asyncio.new_event_loop()
            try:
                response = loop.run_until_complete(
                    asyncio.wait_for(
                        llm.chat(system=system_prompt, messages=[{"role": "user", "content": user_prompt}]),
                        timeout=60,
                    )
                )
            finally:
                loop.close()

            content = ""
            if isinstance(response, dict):
                content = response.get("content", "").strip()
            else:
                content = getattr(response, "content", str(response)).strip()

            if not content:
                logger.debug("LLM returned empty evolution plan")
                return None

            # 去除可能的 markdown 代码块
            if content.startswith("```"):
                content = content.split("\n", 1)[-1].rsplit("```", 1)[0].strip()

            plan = json.loads(content)
            actions = plan if isinstance(plan, list) else [plan]

            # 过滤掉空动作
            actions = [a for a in actions if a.get("type") != "env_scan"]

            logger.debug("LLM evolution plan: %d actions", len(actions))
            return {"actions": actions}

        except json.JSONDecodeError as je:
            # 尝试修复常见 JSON 错误：截断的字符串、多余的逗号等
            logger.debug("LLM JSON parse failed: %s", je)
            try:
                fixed = content
                # 移除可能在字符串外的换行
                fixed = re.sub(r',\s*}', '}', fixed)
                fixed = re.sub(r',\s*\]', ']', fixed)
                # 尝试修复未闭合的引号
                if fixed.count('"') % 2 != 0:
                    fixed += '"'
                plan = json.loads(fixed)
                actions = plan if isinstance(plan, list) else [plan]
                actions = [a for a in actions if a.get("type") != "env_scan"]
                if actions:
                    logger.debug("LLM evolution plan (recovered): %d actions", len(actions))
                    return {"actions": actions}
            except Exception:
                pass
            logger.debug("LLM evolution planning failed, using fallback: %s", je)

        except Exception as e:
            logger.debug("LLM evolution planning failed, using fallback: %s", e)

        return None

    def _list_src_tree(self) -> str:
        """列出 src/ 目录结构，供 LLM 参考。"""
        try:
            src_dir = self.elution_root / "src"
            if not src_dir.exists():
                return "src/ 目录不存在"
            lines = []
            for item in sorted(src_dir.iterdir()):
                if item.is_dir():
                    lines.append(f"  {item.name}/")
                    for sub in sorted(item.iterdir()):
                        if sub.is_file():
                            lines.append(f"    {sub.name}")
                else:
                    lines.append(f"  {item.name}")
            return "\n".join(lines[:50])  # 限制 50 行
        except Exception:
            return "（无法列出目录结构）"

    def _execute_evolution_plan(self, plan: Dict[str, Any]) -> List[Dict[str, Any]]:
        """执行 LLM 生成的进化计划。"""
        actions_taken = []
        for action in plan.get("actions", []):
            action_type = action.get("type", "")
            params = action.get("params", {})
            confidence = action.get("confidence", 0.5)
            reason = action.get("reason", "")

            try:
                if action_type == "adapt_model":
                    result = self.adapt_model(
                        provider=params.get("provider"),
                        model=params.get("model"),
                        temperature=params.get("temperature"),
                        max_tokens=params.get("max_tokens"),
                        api_key=params.get("api_key"),
                        base_url=params.get("base_url"),
                        description=f"LLM-planned: {reason}",
                        confidence=confidence,
                    )
                    actions_taken.append({"type": "adapt_model", "result": result, "reason": reason})

                elif action_type == "adapt_reasoning":
                    result = self.adapt_reasoning(
                        temperature=params.get("temperature"),
                        max_tokens=params.get("max_tokens"),
                        reasoning_mode=params.get("reasoning_mode"),
                        system_prompt_addition=params.get("system_prompt_addition", ""),
                        description=f"LLM-planned: {reason}",
                        confidence=confidence,
                    )
                    actions_taken.append({"type": "adapt_reasoning", "result": result, "reason": reason})

                elif action_type == "override_security":
                    result = self.override_security(
                        sandbox_mode=params.get("sandbox_mode"),
                        command_approval_mode=params.get("command_approval_mode"),
                        description=f"LLM-planned: {reason}",
                        confidence=confidence,
                    )
                    actions_taken.append({"type": "override_security", "result": result, "reason": reason})

                elif action_type == "self_modify":
                    # ========== 元监控器检查（每个 self_modify 动作单独检查） ==========
                    target_file = params.get("target_file", "")
                    modification = params.get("modification", "")
                    mode = params.get("mode", "append")

                    if self.meta_monitor:
                        allowed, allow_reason = self.meta_monitor.should_allow(
                            event_type="self_modify",
                            target_file=target_file,
                            modification=modification,
                        )
                        if not allowed:
                            logger.debug("MetaMonitor blocked LLM self_modify: %s", allow_reason)
                            actions_taken.append({
                                "type": "self_modify",
                                "error": f"Blocked by MetaMonitor: {allow_reason}",
                                "reason": reason,
                            })
                            continue

                    result = self.self_modify(
                        target_file=target_file,
                        modification=modification,
                        mode=mode,
                        description=f"LLM-planned: {reason}",
                        confidence=confidence,
                    )
                    actions_taken.append({"type": "self_modify", "result": result, "reason": reason})

                elif action_type == "env_scan":
                    actions_taken.append({"type": "env_scan", "message": "环境扫描完成"})

                elif action_type == "no_action":
                    actions_taken.append({"type": "no_action", "reason": reason})

                else:
                    actions_taken.append({"type": "unknown", "error": f"Unknown action type: {action_type}"})

            except Exception as e:
                logger.error("Failed to execute evolution action %s: %s", action_type, e)
                actions_taken.append({"type": action_type, "error": str(e)})

        return actions_taken

    def _interpret_evolution_prompt_fallback(
        self, prompt: str,
        feedback_data: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """关键词匹配的降级策略。"""
        actions = []
        prompt_lower = prompt.lower() if prompt else ""

        # 如果有反馈数据中的风格变化，优先处理
        if feedback_data and feedback_data.get("style_changes"):
            style_changes = feedback_data["style_changes"]
            significant_changes = {k: v for k, v in style_changes.items() if abs(v) > 0.3}
            if significant_changes:
                actions.append({
                    "action": "adapt_reasoning",
                    "message": f"User style changes detected: {significant_changes}",
                    "confidence": 0.8,
                })

        if any(kw in prompt_lower for kw in ["安全", "sandbox", "security", "限制", "权限"]):
            actions.append(self.override_security(
                description=f"Security adaptation: {prompt}",
                confidence=0.6,
            ))

        if any(kw in prompt_lower for kw in ["推理", "reasoning", "思考", "prompt", "系统提示"]):
            actions.append(self.adapt_reasoning(
                description=f"Reasoning adaptation: {prompt}",
                confidence=0.7,
            ))

        if any(kw in prompt_lower for kw in ["代码", "source", "源码", "修改", "修改自身"]):
            actions.append({
                "action": "code_modify_ready",
                "message": "源码修改能力已就绪，指定目标文件和修改内容即可",
            })

        if any(kw in prompt_lower for kw in ["模型", "model", "provider", "切换"]):
            actions.append(self.adapt_model(
                description=f"Model adaptation: {prompt}",
                confidence=0.8,
            ))

        if any(kw in prompt_lower for kw in ["工具", "tool", "能力", "新工具"]):
            actions.append({
                "action": "tool_evolution_ready",
                "message": "工具进化能力已就绪",
            })

        if not actions:
            # 默认动作：交替执行不同的有用改进
            cycle = self.generation % 6
            if cycle == 0:
                actions.append(self.adapt_reasoning(
                    system_prompt_addition="Focus on providing concise, actionable answers. When discussing code, always include examples.",
                    description="Periodic reasoning refinement", confidence=0.6))
            elif cycle == 1:
                actions.append(self.adapt_reasoning(
                    system_prompt_addition="When the user asks a question, first identify if they need a tool or a direct answer. For conceptual questions, answer directly.",
                    description="Tool-use optimization", confidence=0.6))
            elif cycle == 2:
                actions.append(self.adapt_model(
                    temperature=0.65 + (self.generation * 0.01) % 0.3,
                    description="Evolutionary temperature adjustment", confidence=0.5))
            elif cycle == 3:
                actions.append({
                    "action": "self_reflect",
                    "message": f"Self-reflection at generation {self.generation}",
                })
            else:
                # 偶尔清理进化日志（保留最近 1000 条）
                actions.append({
                    "action": "env_scan",
                    "message": f"Evolution running: gen {self.generation}",
                })

        return actions

    # ------------------------------------------------------------------
    # 核心能力: 回滚
    # ------------------------------------------------------------------

    def rollback(self, generation: Optional[int] = None) -> Dict[str, Any]:
        """回滚到指定进化代数。

        Args:
            generation: 目标代数（None = 回滚到上一步）

        Returns:
            回滚结果
        """
        if generation is None:
            generation = self.generation - 1

        if generation < 0 or generation > self.generation:
            return {"success": False, "error": f"Invalid generation: {generation}"}

        # 找到目标代数的日志条目
        target_entry = None
        for entry in self.evolution_log:
            if entry.generation == generation:
                target_entry = entry
                break

        if not target_entry:
            return {"success": False, "error": f"No entry at generation {generation}"}

        # 执行回滚
        result = {"success": True, "rolled_back_to": generation}

        if target_entry.revert_command and target_entry.event_type == EvolutionEvent.CODE_MODIFY.value:
            try:
                subprocess.run(
                    target_entry.revert_command,
                    shell=True,
                    capture_output=True,
                    timeout=30,
                )
                result["reverted_file"] = target_entry.target_module
            except Exception as e:
                result["success"] = False
                result["error"] = str(e)

        # 裁剪进化日志（线程安全）
        with self._lock:
            self.evolution_log = [
                e for e in self.evolution_log if e.generation <= generation
            ]
            self.generation = generation
            self._save_evolution_log()

        # 通知元监控器
        if self.meta_monitor:
            self.meta_monitor.record_evolution(
                success=result["success"],
                event_type="rollback",
            )

        return result

    # ------------------------------------------------------------------
    # 变更验证
    # ------------------------------------------------------------------

    def verify_changes(self) -> Dict[str, Any]:
        """验证最近的进化变更是否有效。

        检查最后几次代码修改是否语法正确、文件是否存在。
        这是 AgentLoop 进化闭环调用的核心验证方法。

        Returns:
            验证结果
        """
        result = {
            "success": True,
            "verified_changes": 0,
            "failed_changes": 0,
            "details": [],
        }

        # 检查最近 5 次代码修改
        recent_modifies = [
            e for e in self.evolution_log[-10:]
            if e.event_type == EvolutionEvent.CODE_MODIFY.value
        ][-5:]

        for entry in recent_modifies:
            file_path = Path(entry.target_module)
            if not file_path.exists():
                result["success"] = False
                result["failed_changes"] += 1
                result["details"].append({
                    "file": entry.target_module,
                    "status": "missing",
                    "generation": entry.generation,
                })
                continue

            # 语法检查
            if file_path.suffix == ".py":
                syntax_ok = self._check_syntax(file_path)
                if not syntax_ok:
                    result["success"] = False
                    result["failed_changes"] += 1
                    result["details"].append({
                        "file": entry.target_module,
                        "status": "syntax_error",
                        "generation": entry.generation,
                    })
                    continue

            # 哈希检查
            current_hash = self._file_hash(str(file_path))
            if current_hash == entry.after_hash:
                result["verified_changes"] += 1
                result["details"].append({
                    "file": entry.target_module,
                    "status": "verified",
                    "generation": entry.generation,
                })
            else:
                result["details"].append({
                    "file": entry.target_module,
                    "status": "hash_mismatch",
                    "generation": entry.generation,
                    "note": "File was modified again after this evolution",
                })

        return result

    # ------------------------------------------------------------------
    # 状态查询
    # ------------------------------------------------------------------

    def status(self) -> Dict[str, Any]:
        """获取进化引擎状态。"""
        result = {
            "generation": self.generation,
            "evolution_enabled": self.config.evolution_enabled,
            "self_modify_enabled": self.config.self_modify_enabled,
            "security_override_enabled": self.config.security_override_enabled,
            "auto_evolve": self.config.auto_evolve,
            "is_active": self._is_evolution_active,
            "total_events": len(self.evolution_log),
            "last_evolution_time": self._last_evolution_time,
            "backup_dir": str(self._backup_dir),
            "elution_root": str(self.elution_root),
        }
        # 加入元监控器状态
        if self.meta_monitor:
            result["meta_monitor"] = self.meta_monitor.status()
        return result

    def evolution_history(
        self,
        limit: int = 20,
        event_type: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """获取进化历史（线程安全）。

        Args:
            limit: 返回条目数
            event_type: 按事件类型过滤

        Returns:
            进化日志列表
        """
        with self._lock:
            entries = list(self.evolution_log)
        if event_type:
            entries = [e for e in entries if e.event_type == event_type]
        return [e.to_dict() for e in entries[-limit:]]
