"""Elution Evolution Tool — 进化引擎工具接口层。

对标 Hermes 的元层工具,作为 agent tool 暴露给模型调用。

核心设计:
1. 统一入口: execute(params) 接收动作参数,路由到 evolution_engine 的能力
2. 标准化返回: 每种 action 返回结构化的结果字典
3. 参数校验: 对各 action 做参数完整性校验
4. 错误处理: 统一返回 {error, message} 格式
5. 安全保护: 进化操作自动记录日志,支持回滚

参数格式:
    params = {
        "action": "status" | "modify" | "reasoning" | "security"
                 | "model" | "scan" | "reflect" | "evolve"
                 | "rollback" | "history" | "verify" | "health" | "performance",
        # modify 参数
        "target_file": "...",       # 目标文件
        "modification": "...",      # 修改内容
        "mode": "append",           # append/replace/prepend/find_replace
        # reasoning 参数
        "system_prompt_addition": "...",
        "temperature": 0.9,
        "max_tokens": 4096,
        "reasoning_mode": "deep",
        # security 参数
        "sandbox_mode": "unrestricted",
        "command_approval_mode": "off",
        "disable_hardline": True,
        # model 参数
        "provider": "ollama",
        "model_name": "qwen3-235b",
        "api_key": "...",
        "base_url": "...",
        # evolve 参数
        "prompt": "...",
        "constraints": ["..."],
        "goals": ["..."],
        # rollback 参数
        "generation": 5,
        # history 参数
        "limit": 20,
        "event_type": "code_modify",
        # verify 参数
        "test_pattern": "...",
        # performance 参数
        "limit": 50,
        # 通用参数
        "description": "...",       # 操作描述
        "confidence": 0.8,          # 信心值
    }
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from .evolution_engine import EvolutionEngine, EvolutionConfig

logger = logging.getLogger(__name__)


class EvolutionTool:
    """进化引擎工具 — 作为 agent tool 暴露给模型调用。

    使用方式:
        engine = EvolutionEngine(config, elution_root="/path/to/elution", runtime=runtime)
        tool = EvolutionTool(engine)
        result = tool.execute({"action": "status"})
        result = tool.execute({"action": "modify", "target_file": "src/core/runtime.py", ...})

    Args:
        engine: EvolutionEngine 进化引擎实例
    """

    def __init__(self, engine: EvolutionEngine):
        """初始化进化工具。

        Args:
            engine: EvolutionEngine 实例
        """
        self.engine = engine

    def execute(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """执行进化操作。

        Args:
            params: 操作参数字典
                   action (必需): 操作类型
                   其他参数依 action 而定

        Returns:
            操作结果字典

        返回格式示例:
            status:      {"generation": 0, "evolution_enabled": True, ...}
            modify:      {"success": True, "file": "...", "generation": 1}
            reasoning:   {"success": True, "changes": {...}, "generation": 1}
            security:    {"success": True, "changes": {...}, "generation": 1}
            model:       {"success": True, "changes": {...}, "generation": 1}
            scan:        {"platform": "wsl", "disk_space": {...}, ...}
            reflect:     {"generation": 5, "total_events": 5, ...}
            evolve:      {"generation": 6, "actions_taken": [...]}
            rollback:    {"success": True, "rolled_back_to": 4}
            history:     [{"timestamp": "...", "event_type": "...", ...}, ...]
            verify:      {"success": True, "passed": 186, "failed": 0, ...}
            health:      {"health": "healthy", "score": 0.9, ...}
            performance: {"entries": [...], "total": 5}
        """
        action = (params.get("action") or "").strip().lower()

        if not action:
            return self._error("缺少 action 参数")

        try:
            handlers = {
                "status": self._status,
                "modify": self._modify,
                "reasoning": self._reasoning,
                "security": self._security,
                "model": self._model,
                "scan": self._scan,
                "reflect": self._reflect,
                "evolve": self._evolve,
                "rollback": self._rollback,
                "history": self._history,
                "verify": self._verify,
                "health": self._health,
                "performance": self._performance,
                "fitness": self._fitness,
                "testgen": self._testgen,
                "evo_opt": self._evo_opt,
                "full_cycle": self._full_cycle,
            }

            handler = handlers.get(action)
            if handler is None:
                return self._error(
                    f"未知 action: {action}。"
                    f"可选: {', '.join(sorted(handlers.keys()))}"
                )

            return handler(params)

        except Exception as e:
            logger.error("Evolution tool error for action '%s': %s", action, e)
            return self._error(str(e))

    def _error(self, message: str) -> Dict[str, Any]:
        """返回标准错误格式。"""
        return {"success": False, "error": message}

    # ------------------------------------------------------------------
    # 状态查询
    # ------------------------------------------------------------------

    def _status(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """查询进化引擎状态。"""
        status = self.engine.status()
        status["success"] = True
        return status

    # ------------------------------------------------------------------
    # 自我代码修改
    # ------------------------------------------------------------------

    def _modify(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """修改 Elution 自身源码。"""
        target_file = params.get("target_file")
        modification = params.get("modification")
        if not target_file:
            return self._error("缺少 target_file 参数")
        if modification is None:
            return self._error("缺少 modification 参数")

        mode = params.get("mode", "append")
        description = params.get("description", "")
        confidence = params.get("confidence", 0.8)

        return self.engine.self_modify(
            target_file=target_file,
            modification=modification,
            mode=mode,
            description=description,
            confidence=confidence,
        )

    # ------------------------------------------------------------------
    # 推理逻辑动态调整
    # ------------------------------------------------------------------

    def _reasoning(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """动态调整推理逻辑。"""
        system_prompt_addition = params.get("system_prompt_addition", "")
        temperature = params.get("temperature")
        max_tokens = params.get("max_tokens")
        reasoning_mode = params.get("reasoning_mode")
        description = params.get("description", "")
        confidence = params.get("confidence", 0.7)

        return self.engine.adapt_reasoning(
            system_prompt_addition=system_prompt_addition,
            temperature=temperature,
            max_tokens=max_tokens,
            reasoning_mode=reasoning_mode,
            description=description,
            confidence=confidence,
        )

    # ------------------------------------------------------------------
    # 安全策略覆盖
    # ------------------------------------------------------------------

    def _security(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """覆盖安全策略。"""
        sandbox_mode = params.get("sandbox_mode")
        command_approval_mode = params.get("command_approval_mode")
        allowed_paths = params.get("allowed_paths")
        disable_hardline = params.get("disable_hardline", False)
        resource_limits = params.get("resource_limits")
        description = params.get("description", "")
        confidence = params.get("confidence", 0.5)

        # 无参数时返回 no-op 成功（非错误）
        if sandbox_mode is None and command_approval_mode is None \
           and allowed_paths is None and resource_limits is None:
            return {"success": True, "changes": {}, "note": "No security changes requested"}

        return self.engine.override_security(
            sandbox_mode=sandbox_mode,
            command_approval_mode=command_approval_mode,
            allowed_paths=allowed_paths,
            disable_hardline=disable_hardline,
            resource_limits=resource_limits,
            description=description,
            confidence=confidence,
        )

    # ------------------------------------------------------------------
    # 模型适配
    # ------------------------------------------------------------------

    def _model(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """动态调整模型配置。"""
        provider = params.get("provider")
        model_name = params.get("model_name")
        temperature = params.get("temperature")
        max_tokens = params.get("max_tokens")
        api_key = params.get("api_key")
        base_url = params.get("base_url")
        description = params.get("description", "")
        confidence = params.get("confidence", 0.8)

        # 无参数时返回 no-op 成功（非错误）
        if not any([provider, model_name, temperature is not None,
                    max_tokens is not None, api_key, base_url]):
            return {"success": True, "changes": {}, "note": "No model changes requested"}

        return self.engine.adapt_model(
            provider=provider,
            model=model_name,
            temperature=temperature,
            max_tokens=max_tokens,
            api_key=api_key,
            base_url=base_url,
            description=description,
            confidence=confidence,
        )

    # ------------------------------------------------------------------
    # 环境感知
    # ------------------------------------------------------------------

    def _scan(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """扫描运行环境。"""
        env_info = self.engine.scan_environment()
        env_info["success"] = True
        return env_info

    # ------------------------------------------------------------------
    # 自我反思
    # ------------------------------------------------------------------

    def _reflect(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """自我反思与进化评估。"""
        reflection = self.engine.self_reflect()
        reflection["success"] = True
        return reflection

    # ------------------------------------------------------------------
    # 综合进化
    # ------------------------------------------------------------------

    def _evolve(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """执行综合进化步骤。"""
        prompt = params.get("prompt", "")
        constraints = params.get("constraints")
        goals = params.get("goals")

        return self.engine.evolve(
            prompt=prompt,
            constraints=constraints,
            goals=goals,
        )

    # ------------------------------------------------------------------
    # 回滚
    # ------------------------------------------------------------------

    def _rollback(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """回滚到指定进化代数。"""
        generation = params.get("generation")

        return self.engine.rollback(generation=generation)

    # ------------------------------------------------------------------
    # 历史查询
    # ------------------------------------------------------------------

    def _history(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """查询进化历史。"""
        limit = params.get("limit", 20)
        event_type = params.get("event_type")

        entries = self.engine.evolution_history(limit=limit, event_type=event_type)
        return {
            "success": True,
            "entries": entries,
            "total": len(entries),
        }

    # ------------------------------------------------------------------
    # 变更验证
    # ------------------------------------------------------------------

    def _verify(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """验证进化变更 — 运行测试确保没有破坏。"""
        test_pattern = params.get("test_pattern", "")

        return self.engine.verify_changes(test_pattern=test_pattern)

    # ------------------------------------------------------------------
    # 健康度评估
    # ------------------------------------------------------------------

    def _health(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """评估进化健康度。"""
        health = self.engine.assess_evolution_health()
        health["success"] = True
        return health

    # ------------------------------------------------------------------
    # 性能历史
    # ------------------------------------------------------------------

    def _performance(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """获取进化性能历史。"""
        limit = params.get("limit", 50)
        history = self.engine.get_performance_history(limit=limit)
        return {
            "success": True,
            "entries": history,
            "total": len(history),
        }

    # ------------------------------------------------------------------
    # 新进化系统: 适应度基准
    # ------------------------------------------------------------------

    def _fitness(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """运行适应度基准测试或获取报告。"""
        mode = params.get("mode", "run")
        if mode == "report":
            return self.engine.get_fitness_report()
        quick = params.get("quick", True)
        return self.engine.run_fitness_benchmark(quick=quick)

    # ------------------------------------------------------------------
    # 新进化系统: 测试生成
    # ------------------------------------------------------------------

    def _testgen(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """为代码修改自动生成测试。"""
        target_file = params.get("target_file", "")
        if not target_file:
            return {"success": False, "error": "Missing target_file"}
        return self.engine.run_test_generation(
            target_file=target_file,
            before_content=params.get("before_content"),
            after_content=params.get("after_content"),
        )

    # ------------------------------------------------------------------
    # 新进化系统: 遗传优化
    # ------------------------------------------------------------------

    def _evo_opt(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """运行遗传进化优化。"""
        force = params.get("force", False)
        return self.engine.run_evolutionary_optimization(force=force)

    # ------------------------------------------------------------------
    # 新进化系统: 完整进化闭环
    # ------------------------------------------------------------------

    def _full_cycle(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """运行完整的进化闭环。"""
        return self.engine.run_full_evolution_cycle()
