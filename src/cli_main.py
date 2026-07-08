"""Elution CLI 主入口 — 进化引擎驱动的智能体交互入口。

Elution AI 是一个真正可以自我进化的 AGI。进化引擎是 Elution 的核心控制器，
管理 AgentLoop 作为其执行器。

运行模式：
  1. 交互模式 (--mode interactive / -i): 用户驱动，等待用户输入后执行 AgentLoop
  2. 自主模式 (--mode autonomous / -a): 自主进化，定时触发进化循环

用法:
    elution                              # 默认交互模式（进化引擎驱动）
    elution --mode interactive           # 交互模式（进化引擎驱动）
    elution --mode autonomous            # 自主模式
    elution --legacy --interactive       # 传统模式（AgentLoop 直接驱动）
    elution --prompt "你好" --mock       # 单次对话模拟
    elution --mode autonomous --evolve-interval 60  # 自主模式，60秒进化间隔
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


# =============================================================================
# 参数解析
# =============================================================================

def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """解析命令行参数。

    Args:
        argv: 命令行参数列表，默认为 sys.argv[1:]

    Returns:
        解析后的命名空间
    """
    parser = argparse.ArgumentParser(
        prog="elution",
        description="Elution AI — 自我进化的 AGI 智能体",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "统一入口 — 默认以交互模式启动，运行时通过 / 命令切换:\n"
            "  /help      查看所有命令\n"
            "  /status    查看进化引擎状态\n"
            "  /fitness   运行适应度基准测试\n"
            "  /evolve    触发一次完整进化闭环\n"
            "  /auto [N]  切换到自主进化模式（N秒一轮）\n"
            "  /rollback  回滚最近一次进化修改\n"
            "\n"
            "示例:\n"
            "  python main.py                                          # 交互模式（默认）\n"
            "  python main.py --mock                                   # 模拟模式（无需 LLM）\n"
            "  python main.py --prompt \"你好\" --mock                   # 单次对话\n"
            "  python main.py --llm-provider ollama --model qwen3.6-27b  # 使用 Ollama\n"
            "  python main.py --mode autonomous --evolve-interval 60    # 直接自主模式\n"
            "  python main.py --legacy                                 # 传统模式\n"
        ),
    )

    # 运行模式
    parser.add_argument(
        "--mode", "-M",
        type=str,
        choices=["interactive", "autonomous"],
        default="interactive",
        help="运行模式: interactive (默认), autonomous (自主进化)",
    )
    parser.add_argument(
        "--legacy",
        action="store_true",
        default=False,
        help="使用传统模式（AgentLoop 直接驱动，不进过进化控制器）",
    )

    # 配置文件
    parser.add_argument(
        "--config", "-c",
        type=str,
        default=None,
        help="YAML 配置文件路径 (默认 ~/.elution/config.yaml)",
    )

    # LLM 配置
    parser.add_argument(
        "--llm-provider",
        type=str,
        default=None,
        help="LLM 提供商 (openai/ollama/openrouter, 默认从 config 读取)",
    )
    parser.add_argument(
        "--model", "-m",
        type=str,
        default=None,
        help="LLM 模型名称",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="LLM API 密钥 (或设置 OPENAI_API_KEY 环境变量)",
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default=None,
        help="LLM API 基础 URL",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="最大输出 token 数",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="采样温度 (0.0-2.0)",
    )

    # 进化配置
    parser.add_argument(
        "--evolve-interval",
        type=int,
        default=None,
        help="自主模式下进化间隔（秒，默认 3600）",
    )
    parser.add_argument(
        "--evolve-max-cycles",
        type=int,
        default=None,
        help="自主模式下最大进化周期数",
    )
    parser.add_argument(
        "--evolve-prompt",
        type=str,
        default=None,
        help="进化方向描述 prompt",
    )
    parser.add_argument(
        "--evolve-constraints",
        type=str,
        default=None,
        nargs="*",
        help="进化约束（可指定多个）",
    )
    parser.add_argument(
        "--evolve-goals",
        type=str,
        default=None,
        nargs="*",
        help="进化目标（可指定多个）",
    )

    # 通用选项
    parser.add_argument(
        "--memory-dir",
        type=str,
        default=None,
        help="记忆存储目录路径",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        default=False,
        help="开启详细日志输出",
    )

    # 交互选项
    parser.add_argument(
        "--interactive", "-I",
        action="store_true",
        default=False,
        help="进入交互式 REPL 模式 (多轮对话) [传统模式]",
    )
    parser.add_argument(
        "--prompt", "-p",
        type=str,
        default=None,
        help="单条 prompt 输入 (非交互模式)",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        default=False,
        help="使用内置 MockLLM (无需真实 LLM)",
    )
    parser.add_argument(
        "--stream",
        action="store_true",
        default=False,
        help="启用流式输出 (逐字显示模型回复)",
    )
    parser.add_argument(
        "--no-genesis",
        action="store_true",
        default=False,
        help="跳过 Genesis 阶段（冷启动初始化）",
    )

    return parser.parse_args(argv)


# =============================================================================
# 配置构建
# =============================================================================

def build_config(args: argparse.Namespace) -> Dict[str, Any]:
    """根据命令行参数和配置文件构建配置字典。

    优先级: 命令行参数 > 配置文件 > 默认值

    Args:
        args: argparse 解析后的命名空间

    Returns:
        合并后的配置字典
    """
    from .config import build_config as config_build

    cli_overrides = {}
    if args.llm_provider:
        cli_overrides["default_provider"] = args.llm_provider
    if args.model:
        cli_overrides["model"] = args.model
    if args.api_key:
        cli_overrides["api_key"] = args.api_key
    if args.base_url:
        cli_overrides["base_url"] = args.base_url
    if args.max_tokens:
        cli_overrides["max_tokens"] = args.max_tokens
    if args.temperature is not None:
        cli_overrides["temperature"] = args.temperature

    config = config_build(config_path=args.config, cli_overrides=cli_overrides)
    return config


# =============================================================================
# 日志配置
# =============================================================================

def setup_logging(verbose: bool = False) -> None:
    """配置日志输出。

    Args:
        verbose: 是否开启详细日志
    """
    level = logging.DEBUG if verbose else logging.INFO
    format_str = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    logging.basicConfig(level=level, format=format_str)


# =============================================================================
# LLM 客户端构建
# =============================================================================

def build_llm_client(args: argparse.Namespace, config: Dict[str, Any]) -> Any:
    """构建 LLM 客户端。

    Args:
        args: 命令行参数
        config: 配置字典

    Returns:
        LLM 客户端实例
    """
    if args.mock:
        from .llm.base import MockLLMClient
        llm = MockLLMClient()
        logger.info("使用 MockLLM (模拟模式)")
        return llm

    from .config import get_provider_config

    provider_name = config.get("default_provider", "openai")
    provider_cfg = get_provider_config(config, provider_name)

    api_key = args.api_key or provider_cfg.get("api_key", "")
    base_url = args.base_url or provider_cfg.get("base_url", "")
    model_name = args.model or provider_cfg.get("model", "")

    # 检查模型是否已配置
    if not model_name:
        print()
        print("=" * 60)
        print("  错误: 未检测到 LLM 模型配置。")
        print()
        print("  首次使用请先运行配置助手:")
        print()
        print("    python3 setup_config.py")
        print()
        print("  或者使用模拟模式快速体验:")
        print()
        print("    python3 main.py --mock")
        print()
        print("  也可以直接指定模型参数:")
        print()
        print("    python3 main.py --llm-provider ollama --model 模型名")
        print("                 --base-url http://服务器地址:端口/v1")
        print()
        print("=" * 60)
        print()
        sys.exit(1)

    if not api_key and provider_name != "ollama":
        logger.warning("未设置 API key，请设置 --api-key 或 ELUTION_API_KEY 环境变量")

    from .llm.openai_client import OpenAIClient

    llm = OpenAIClient(
        model=model_name,
        api_key=api_key,
        base_url=base_url,
        max_tokens=args.max_tokens or config.get("agent", {}).get("max_tokens", 4096),
        temperature=args.temperature or config.get("agent", {}).get("temperature", 0.7),
        no_proxy=config.get("llm", {}).get("no_proxy", True),
    )
    logger.info("使用 LLM: %s (%s)", provider_name, model_name)
    return llm


# =============================================================================
# 进化引擎入口
# =============================================================================

async def run_evolution_controller(
    args: argparse.Namespace,
    config: Dict[str, Any],
    llm: Any,
) -> Dict[str, Any]:
    """通过进化控制器运行 Elution。

    进化控制器是 Elution 的核心入口，管理进化引擎和 AgentLoop。

    Args:
        args: 命令行参数
        config: 配置字典
        llm: LLM 客户端

    Returns:
        运行结果
    """
    from .core.evolution_controller import (
        EvolutionController,
        EvolutionControllerConfig,
        EvolutionMode,
    )

    # 构建进化控制器配置
    mode = EvolutionMode.INTERACTIVE if args.mode == "interactive" else EvolutionMode.AUTONOMOUS

    controller_config = EvolutionControllerConfig(
        mode=mode,
        evolution_interval=args.evolve_interval or 3600,
        max_evolution_cycles=args.evolve_max_cycles or 10000,
        genesis_mode=not args.no_genesis,
        auto_reflect=True,
        reflect_frequency=10,
        elution_root=os.environ.get("ELUTION_ROOT", ""),
    )

    # 构建 AgentLoop 配置
    agent_cfg = config.get("agent", {}).copy()
    agent_cfg.setdefault("max_turns", 5)
    agent_cfg.setdefault("context_length", 131072)
    agent_cfg.setdefault("compression_enabled", config.get("compression", {}).get("enabled", True))
    agent_cfg.setdefault("compression_threshold", config.get("compression", {}).get("threshold", 0.85))

    # 记忆配置
    memory_cfg = config.get("memory", {})
    agent_cfg.setdefault("memory_db_path", memory_cfg.get("db_path", "~/.elution/memory.db"))

    # 创建进化控制器
    controller = EvolutionController(
        config=controller_config,
        llm_client=llm,
        agent_config=agent_cfg,
    )

    # 进化方向
    evolve_kwargs = {}
    if args.evolve_prompt:
        evolve_kwargs["prompt"] = args.evolve_prompt
    if args.evolve_constraints:
        evolve_kwargs["constraints"] = args.evolve_constraints
    if args.evolve_goals:
        evolve_kwargs["goals"] = args.evolve_goals
    # 运行
    if mode == EvolutionMode.INTERACTIVE:
        # 静默启动——不打印系统信息，直接进入对话
        logger.info(
            "Starting interactive mode: mode=%s, interval=%ds",
            mode.value,
            controller_config.evolution_interval,
        )

        await controller.run_interactive(
            stream=args.stream,
            enhanced=True,
        )

        return {"mode": "interactive", "status": "completed"}

    elif mode == EvolutionMode.AUTONOMOUS:
        # 自主模式：最小化输出
        logger.info(
            "Starting autonomous mode: interval=%ds, max_cycles=%s",
            controller_config.evolution_interval,
            controller_config.max_evolution_cycles,
        )

        result = await controller.run_autonomous(
            interval=args.evolve_interval,
            max_cycles=args.evolve_max_cycles,
            **evolve_kwargs,
        )

        logger.info(
            "Autonomous evolution complete: %d evolutions, %d cycles",
            result.get("total_evolutions", 0),
            len(result.get("cycles", [])),
        )

        return result

    else:
        return {"success": False, "error": f"Unknown mode: {mode}"}


# =============================================================================
# 传统模式入口（向后兼容）
# =============================================================================

async def run_legacy_mode(
    args: argparse.Namespace,
    config: Dict[str, Any],
    llm: Any,
) -> Dict[str, Any]:
    """传统模式 — AgentLoop 直接驱动（向后兼容）。

    Args:
        args: 命令行参数
        config: 配置字典
        llm: LLM 客户端

    Returns:
        运行结果
    """
    from .core.agent_loop import AgentLoop

    # 构建 Agent 配置
    agent_cfg = config.get("agent", {}).copy()
    agent_cfg.setdefault("max_turns", 5)
    agent_cfg.setdefault("context_length", 131072)
    agent_cfg.setdefault("compression_enabled", config.get("compression", {}).get("enabled", True))
    agent_cfg.setdefault("compression_threshold", config.get("compression", {}).get("threshold", 0.85))

    # 记忆配置
    memory_cfg = config.get("memory", {})
    agent_cfg.setdefault("memory_db_path", memory_cfg.get("db_path", "~/.elution/memory.db"))

    agent = AgentLoop(llm_client=llm, config=agent_cfg)

    # 选择运行模式
    if args.interactive:
        from .repl import interactive_repl as repl_interactive
        await repl_interactive(agent, stream=args.stream, enhanced=True)
    elif args.prompt:
        if args.stream:
            from .repl import non_interactive_stream as repl_stream
            await repl_stream(agent, args.prompt, enhanced=True)
        else:
            response = await agent.run(args.prompt)
            print(response)
    else:
        # 默认进入交互模式
        await repl_interactive(agent, stream=args.stream, enhanced=True)

    return {"mode": "legacy", "status": "completed"}


# =============================================================================
# 主入口
# =============================================================================

def main(argv: Optional[List[str]] = None) -> None:
    """CLI 主入口函数。

    流程:
      1. 解析命令行参数
      2. 加载配置
      3. 构建 LLM 客户端
      4. 选择运行模式（进化引擎 / 传统模式）

    Args:
        argv: 命令行参数 (用于测试时传入)
    """
    args = parse_args(argv)

    # 配置日志
    setup_logging(args.verbose)

    # 构建配置
    config = build_config(args)

    logger.info("启动 Elution AI — 自我进化的 AGI 智能体")
    logger.debug("配置: %s", json.dumps(config, ensure_ascii=False, default=str))

    # 构建 LLM 客户端
    llm = build_llm_client(args, config)

    try:
        if args.legacy:
            # 传统模式 — 显式 --legacy 才走这条路径
            logger.info("使用传统模式 (AgentLoop 直接驱动)")
            asyncio.run(run_legacy_mode(args, config, llm))
        else:
            # 进化引擎模式 — 默认路径（包含 --interactive 标志）
            logger.info("使用进化引擎模式 (%s)", args.mode)
            asyncio.run(run_evolution_controller(args, config, llm))
    except KeyboardInterrupt:
        print("\n[系统] 已中断，再见！")
    except Exception as e:
        logger.error("运行错误: %s", e, exc_info=True)
        print(f"\n[错误] {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
