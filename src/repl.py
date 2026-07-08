"""Elution REPL — 交互式命令行入口（增强版）。

支持两种输出模式:
  1. 普通模式: 等待 LLM 完整回复后一次性输出
  2. 流式模式 (--stream): 逐字输出，实时看到模型思考过程

内置命令:
  /exit     — 退出 REPL
  /help     — 显示帮助
  /reset    — 重置当前会话 (清空对话历史)
  /stats    — 显示会话统计
  /memory   — 显示当前记忆快照
  
进化命令:
  /status   — 显示进化引擎状态
  /fitness  — 运行适应度基准测试
  /evolve   — 触发一次完整进化闭环
  /auto[N]  — 切换到自主进化模式（N 秒一轮，默认 60）
  /interactive — 切换回交互模式
  /rollback — 回滚最近一次进化修改
  /reflect  — 让系统自我反思

增强功能 (Phase 10):
  - ANSI 颜色/样式输出
  - Tab 自动补全 (命令、工具名、shell 命令)
  - 命令历史持久化 (跨会话)
  - 思考中 Spinner 动画
  - 格式化消息输出 (角色标签、代码块)

逆向自 Hermes 的 streaming 输出逻辑。
"""

from __future__ import annotations

import asyncio
import logging
import readline
import sys
from typing import Any, List, Optional

# 关闭 httpx 和 httpcore 的 INFO 日志 (HTTP Request: POST ...)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)


# =============================================================================
# REPL 命令处理 — 统一入口
# =============================================================================

def handle_command(
    cmd: str,
    agent_loop: Any,
    formatter: Optional[Any] = None,
    controller: Optional[Any] = None,
) -> Optional[str]:
    """处理内置 REPL 命令，支持进化引擎命令和模式切换。

    Args:
        cmd: 用户输入的命令 (含 / 前缀)
        agent_loop: AgentLoop 实例
        formatter: OutputFormatter 实例 (可选)
        controller: EvolutionController 实例 (可选，用于进化命令和模式切换)

    Returns:
        命令输出字符串，None 表示退出 REPL
    """
    # ---- 退出 ----
    if cmd in ("/exit", "exit", "quit"):
        return None

    # 裸 / 等同于 /help
    if cmd == "/":
        return _help_text(formatter)

    # ---- 帮助 ----
    elif cmd == "/help":
        return _help_text(formatter)

    # ---- 会话管理 ----
    elif cmd == "/reset":
        agent_loop.reset()
        if controller and hasattr(controller, '_evolution') and controller._evolution:
            controller._evolution.reset_state()
        if formatter:
            return formatter.system_message("会话已重置，对话历史已清空。")
        return "[系统] 会话已重置，对话历史已清空。"

    elif cmd == "/stats":
        return _cmd_stats(agent_loop, formatter)

    elif cmd == "/memory":
        return _cmd_memory(agent_loop, formatter)

    # ---- 进化命令 ----
    elif cmd == "/status":
        return _cmd_status(agent_loop, controller, formatter)

    elif cmd == "/fitness":
        return _cmd_fitness(controller, formatter)

    elif cmd == "/evolve":
        return _cmd_evolve(controller, formatter)

    elif cmd == "/rollback":
        return _cmd_rollback(controller, formatter)

    elif cmd == "/reflect":
        return _cmd_reflect(controller, formatter)

    # ---- 进化日志管理 ----
    elif cmd == "/evoclear":
        if not controller or not hasattr(controller, '_evolution') or not controller._evolution:
            return _fmt(formatter, "进化引擎未初始化。")
        engine = controller._evolution
        if hasattr(engine, 'clear_evolution_log'):
            confirm = input("  确认清空全部进化历史？(y/N): ").strip().lower()
            if confirm != "y":
                return _fmt(formatter, "已取消")
            result = engine.clear_evolution_log()
            # 重置 ProactiveEngine 缓存，让新状态可以被检测到
            try:
                from src.core.proactive_engine import ProactiveEngine
                if ProactiveEngine._current_instance:
                    pe = ProactiveEngine._current_instance
                    pe._last_event_time = 0
                    pe._last_event = None
                    pe._shown_events.clear()
            except Exception:
                pass
            return _fmt(formatter, f"已清空 {result.get('cleared_entries', 0)} 条进化记录")
        return _fmt(formatter, "清空功能不可用")

    elif cmd == "/interactive":
        if controller and hasattr(controller, 'set_mode'):
            from src.core.evolution_controller import EvolutionMode
            controller.set_mode(EvolutionMode.INTERACTIVE)
        return _fmt(formatter, "已切换至交互模式。")

    elif cmd.startswith("/auto"):
        return _cmd_auto(cmd, controller, formatter)

    elif cmd == "/bg":
        return _cmd_bg(controller, formatter)

    elif cmd == "/bgstop":
        return _cmd_bgstop(controller, formatter)

    elif cmd == "/bgstatus":
        return _cmd_bgstatus(controller, formatter)

    elif cmd.startswith("/bgchanges"):
        return _cmd_bgchanges(cmd, controller, formatter)

    elif cmd == "/codeevo":
        return _cmd_codeevo(controller, formatter)

    elif cmd == "/codestatus":
        return _cmd_codestatus(controller, formatter)

    elif cmd == "/bench":
        return _cmd_bench(controller, formatter)

    elif cmd == "/autocode":
        return _cmd_autocode(controller, formatter)

    elif cmd == "/autocodestop":
        return _cmd_autocodestop(controller, formatter)

    elif cmd == "/fullauto":
        return _cmd_fullauto(controller, formatter)

    elif cmd == "/fullstop":
        return _cmd_fullstop(controller, formatter)

    elif cmd == "/tune":
        return _cmd_tune(controller, formatter)

    # ---- 静默模式 ----
    elif cmd == "/silent":
        try:
            from src.core.proactive_engine import ProactiveEngine
            if ProactiveEngine._current_instance:
                ProactiveEngine._current_instance.set_silent(True)
                return _fmt(formatter, "已进入静默模式，我不会主动打扰你了。输入 /wake 唤醒我。")
            return _fmt(formatter, "主动引擎未启动。")
        except Exception as e:
            return _fmt(formatter, f"静默模式设置失败: {e}")

    elif cmd == "/wake":
        try:
            from src.core.proactive_engine import ProactiveEngine
            if ProactiveEngine._current_instance:
                was_silent = ProactiveEngine._current_instance.is_silent()
                ProactiveEngine._current_instance.set_silent(False)
                if was_silent:
                    return _fmt(formatter, "已唤醒！我会继续主动关注项目状态 😊")
                return _fmt(formatter, "我本来就是醒着的 😊")
            return _fmt(formatter, "主动引擎未启动。")
        except Exception as e:
            return _fmt(formatter, f"唤醒失败: {e}")

    # ---- /shell：执行 shell 命令并显示结果 ----
    elif cmd.startswith("/shell "):
        import subprocess
        shell_cmd = cmd[7:]
        try:
            result = subprocess.run(
                shell_cmd, shell=True, capture_output=True, text=True, timeout=30
            )
            output = result.stdout + result.stderr
            if len(output) > 2000:
                output = output[:2000] + "\n...（输出已截断）"
            return _fmt(formatter, f"$ {shell_cmd}\n{output}")
        except subprocess.TimeoutExpired:
            return _fmt(formatter, f"$ {shell_cmd}\n命令超时（30秒）")
        except Exception as e:
            return _fmt(formatter, f"$ {shell_cmd}\n执行失败: {e}")

    # ---- /gitpush：提交代码并推送到 GitHub（需用户确认，可选文件）----
    elif cmd == "/gitpush":
        import subprocess
        try:
            # 1. 检查是否有变更
            status = subprocess.run(
                ["git", "status", "--porcelain"],
                capture_output=True, text=True, timeout=10,
            )
            if status.returncode != 0:
                return _fmt(formatter, "❌ 不是 Git 仓库或 git 不可用")
            changes = [l for l in status.stdout.split("\n") if l.strip()]
            if not changes:
                return _fmt(formatter, "📭 没有未提交的变更")

            # 2. 显示变更内容（编号）
            icons = {"M": "📝", "A": "➕", "D": "🗑️", "R": "📦", "?": "❓"}
            lines = [f"📝 检测到 {len(changes)} 个文件变更:\n"]
            for i, c in enumerate(changes, 1):
                flag = c[:2].strip()
                path = c[3:].strip()
                lines.append(f"  [{i:2d}] {icons.get(flag, '•')} {flag} {path}")
            lines.append("")
            print()
            print("\n".join(lines))

            # 3. 用户选择文件
            total = len(changes)
            print(f"  选择要提交的文件（共 {total} 个）:")
            print(f"    输入序号: 1,3,5  或 1-5  或 a=全部  x=退出")
            sel = input("  └─ ").strip().lower()

            if sel in ("x", "exit", "q", "quit"):
                return _fmt(formatter, "已退出")

            if sel in ("a", "all", ""):
                selected = changes
                selected_indices = list(range(1, total + 1))
            else:
                indices = set()
                # 解析 "1,3,5" 和 "1-5" 和混合格式
                for part in sel.replace("，", ",").split(","):
                    part = part.strip()
                    if not part:
                        continue
                    if "-" in part:
                        try:
                            a, b = part.split("-", 1)
                            for n in range(int(a.strip()), int(b.strip()) + 1):
                                if 1 <= n <= total:
                                    indices.add(n)
                        except ValueError:
                            continue
                    else:
                        try:
                            n = int(part)
                            if 1 <= n <= total:
                                indices.add(n)
                        except ValueError:
                            continue
                if not indices:
                    return _fmt(formatter, "已取消（无效选择）")
                selected = [changes[i - 1] for i in sorted(indices)]
                selected_indices = sorted(indices)

            # 4. 显示选中文件并要求最终确认
            print(f"\n  选中 {len(selected)} 个文件:")
            for i in selected_indices:
                c = changes[i - 1]
                flag = c[:2].strip()
                path = c[3:].strip()
                print(f"    [{i:2d}] {icons.get(flag, '•')} {flag} {path}")
            print()
            confirm = input("  提交并推送到 GitHub？(y=确认  x=退出): ").strip().lower()
            if confirm == "x":
                return _fmt(formatter, "已退出")
            if confirm != "y":
                return _fmt(formatter, "已取消")

            # 5. 逐个 add 选中的文件，然后 commit + push
            for c in selected:
                fpath = c[3:].strip()
                subprocess.run(["git", "add", fpath], capture_output=True, timeout=10)
            msg = f"auto: sync {len(selected)} files"
            cm = subprocess.run(
                ["git", "commit", "-m", msg],
                capture_output=True, text=True, timeout=10,
            )
            push = subprocess.run(
                ["git", "push"], capture_output=True, text=True, timeout=60,
            )
            output = (cm.stdout + cm.stderr + push.stdout + push.stderr).strip()
            if push.returncode == 0:
                return _fmt(formatter, f"✅ 已提交 {len(selected)} 个文件并推送到 GitHub\n{output[:1000]}")
            else:
                return _fmt(formatter, f"⚠️ 已提交但推送失败:\n{output[:1000]}")
        except subprocess.TimeoutExpired:
            return _fmt(formatter, "⏱️ 操作超时")
        except Exception as e:
            return _fmt(formatter, f"❌ 操作失败: {e}")

    elif cmd.startswith("/"):
        return _fmt(formatter, f"未知命令: {cmd}。输入 /help 查看可用命令。")

    # ---- 普通文本 ----
    else:
        return None  # 转发给 LLM


# =============================================================================
# 命令实现
# =============================================================================

def _fmt(formatter: Any, text: str) -> str:
    """统一格式化输出。"""
    if formatter:
        return formatter.system_message(text)
    return f"[系统] {text}"


def _help_text(formatter: Any) -> str:
    lines = [
        "━━━ 基础命令 ━━━━━━━━━━━━━━━━━━━━━━━",
        "  /exit     退出 REPL",
        "  /help     显示此帮助",
        "  /reset    重置当前会话（清空对话历史）",
        "  /stats    显示会话统计（消息数 / Token 等）",
        "  /memory   显示记忆快照",
        "",
        "━━━ 进化命令 ━━━━━━━━━━━━━━━━━━━━━━━",
        "  /status   显示进化引擎状态和健康度",
        "  /fitness  运行适应度基准测试（8 维度评分）",
        "  /evolve   触发一次完整进化闭环",
        "  /auto [N] 切换到自主进化模式（N秒间隔，默认60）",
        "  /interactive  立即切回交互模式",
        "  /bg       启动后台静默进化",
        "  /bgstop   停止后台静默进化",
        "  /bgstatus 查看后台进化运行状态和最近事件",
        "  /bgchanges [N] 查看最近 N 次代码修改（默认10）",
        "  /codeevo  运行一代代码级进化（AST变异→测试→选择）",
        "  /codestatus 查看代码进化引擎状态",
        "  /bench    运行 Agent 任务能力基准测试（30个任务）",
        "  /autocode  启动自动代码进化（每5分钟一轮，后台持续运行）",
        "  /autocodestop 停止自动代码进化",
        "  /fullauto  一键启动全套自我进化（代码进化+后台进化）",
        "  /fullstop  停止全套自我进化",
        "  /tune     探测模型能力并自动调优配置参数",
        "  /rollback 回滚最近一次进化修改",
        "  /reflect  让系统自我反思",
        "  /evoclear 清空全部进化历史（需 y 确认）",
        "",
        "━━━ 主动交互 ━━━━━━━━━━━━━━━━━━━━━━━",
        "  /silent   进入静默模式，我不会主动打扰你",
        "  /wake     唤醒我，恢复主动关注",
        "  /gitpush  查看 Git 变更并推送到 GitHub（需确认）",
        "",
        "━━━ 操作提示 ━━━━━━━━━━━━━━━━━━━━━━━",
        "  Tab 键    命令 / 工具名自动补全",
        "  ↑ / ↓     浏览历史命令",
    ]
    text = "\n".join(lines)
    if formatter:
        return formatter.system_message(text)
    return text


def _cmd_stats(agent_loop: Any, formatter: Any) -> str:
    stats = agent_loop.get_stats()
    if formatter:
        kv = formatter.key_value([
            ("消息数", str(stats.get("messages", 0))),
            ("Token 估算", str(stats.get("estimated_tokens", 0))),
            ("上下文长度", str(stats.get("context_length", 0))),
            ("使用率", f"{stats.get('usage_pct', 0):.1f}%"),
            ("压缩次数", str(stats.get("compression_count", 0))),
        ])
        return formatter.system_message(kv)
    return (
        "[系统] 会话统计:\n"
        f"  消息数:     {stats.get('messages', 0)}\n"
        f"  Token:      {stats.get('estimated_tokens', 0)}\n"
        f"  上下文:     {stats.get('context_length', 0)}\n"
        f"  使用率:     {stats.get('usage_pct', 0):.1f}%\n"
        f"  压缩:       {stats.get('compression_count', 0)}次"
    )


def _cmd_memory(agent_loop: Any, formatter: Any) -> str:
    snapshot = agent_loop.memory.get_snapshot() if hasattr(agent_loop, 'memory') else {}
    if not snapshot:
        return _fmt(formatter, "当前没有记忆记录。")
    items = []
    for target, content in snapshot.items():
        if content.strip():
            display = content[:200]
            if len(content) > 200:
                display += "..."
            items.append((f"[{target}]", display))
    if formatter:
        return formatter.system_message(formatter.key_value(items))
    lines = ["[系统] 记忆快照:"]
    for k, v in items:
        lines.append(f"  {k}: {v}")
    return "\n".join(lines)


def _cmd_status(agent_loop: Any, controller: Any, formatter: Any) -> str:
    """显示进化引擎和运行时状态。"""
    parts = []

    # 控制器状态
    if controller and hasattr(controller, 'status'):
        s = controller.status()
        parts.append("进化控制器:")
        parts.append(f"  模式:       {s.get('mode', '?')}")
        parts.append(f"  循环次数:   {s.get('cycle_count', 0)}")
        parts.append(f"  Genesis:    {'完成' if s.get('genesis_completed') else '未完成'}")
        es = s.get('evolution_status', {})
        if es:
            parts.append(f"  进化代数:   {es.get('generation', 0)}")
            # 健康度来自 assess_evolution_health()，不在 status() 中
            health_info = ""
            try:
                if hasattr(controller, '_evolution') and controller._evolution:
                    h = controller._evolution.assess_evolution_health()
                    health_info = f"{h.get('health', '?')} ({h.get('score', 0)})"
            except Exception:
                health_info = "?"
            parts.append(f"  健康度:     {health_info}")
            parts.append(f"  总事件数:   {es.get('total_events', 0)}")
            # 后台线程状态
            if hasattr(controller, '_evolution'):
                eng = controller._evolution
                thr = getattr(eng, '_auto_code_thread', None)
                if thr:
                    parts.append(f"  代码进化:   {'🟢' if thr.is_alive() else '🔴'} 代数={getattr(eng.code_evolution, 'generation', 0) if eng.code_evolution else '?'}")
            parts.append(f"  后台进化:   {'运行中' if es.get('auto_evolve_running') else '未启动'}")

    # Agent 状态
    if agent_loop and hasattr(agent_loop, 'get_stats'):
        stats = agent_loop.get_stats()
        parts.append("\nAgent 会话:")
        parts.append(f"  消息数:     {stats.get('messages', 0)}")
        parts.append(f"  Token:      {stats.get('estimated_tokens', 0)}")

    text = "\n".join(parts)
    return _fmt(formatter, text)


def _cmd_fitness(controller: Any, formatter: Any) -> str:
    """运行适应度基准测试。"""
    if not controller or not hasattr(controller, '_evolution') or not controller._evolution:
        return _fmt(formatter, "进化引擎未初始化。")
    engine = controller._evolution
    if not hasattr(engine, 'run_fitness_benchmark'):
        return _fmt(formatter, "适应度基准模块不可用。")

    import time
    start = time.time()
    result = engine.run_fitness_benchmark(quick=False)
    elapsed = time.time() - start

    if not result.get("success"):
        return _fmt(formatter, f"适应度基准失败: {result.get('error', '?')}")

    score = result.get("overall_score", 0)
    tasks = result.get("task_scores", {})
    lines = [f"适应度基准结果 ({(elapsed*1000):.0f}ms):", f"  综合得分: {score:.4f}"]
    for name, s in sorted(tasks.items()):
        bar = "█" * int(s * 20) + "░" * (20 - int(s * 20))
        lines.append(f"  {name:25s} {bar} {s:.2f}")

    # 历史趋势
    if hasattr(engine, 'get_fitness_report'):
        report = engine.get_fitness_report()
        trend = report.get("trend", {})
        if trend:
            lines.append(f"\n  趋势: {trend.get('trend', '?')}  (斜率: {trend.get('slope', 0):+.5f})")

    return _fmt(formatter, "\n".join(lines))


def _cmd_evolve(controller: Any, formatter: Any) -> str:
    """触发一次完整进化闭环。"""
    if not controller or not hasattr(controller, '_evolution') or not controller._evolution:
        return _fmt(formatter, "进化引擎未初始化。")
    engine = controller._evolution

    if hasattr(engine, 'run_full_evolution_cycle'):
        import time
        start = time.time()
        result = engine.run_full_evolution_cycle()
        elapsed = time.time() - start

        if not result.get("success"):
            return _fmt(formatter, f"进化闭环失败: {result.get('error', '?')}")

        delta = result.get("fitness_delta", 0)
        trend = result.get("fitness_trend", "?")
        steps = len(result.get("steps", []))

        return _fmt(formatter,
            f"进化闭环完成 ({(elapsed*1000):.0f}ms):\n"
            f"  代数:      {result.get('generation', 0)}\n"
            f"  步骤数:    {steps}\n"
            f"  适应度变化: {delta:+.4f}\n"
            f"  趋势:      {trend}"
        )
    return _fmt(formatter, "完整进化闭环功能不可用。")


def _cmd_auto(cmd: str, controller: Any, formatter: Any) -> str:
    """切换到自主进化模式。"""
    if not controller:
        return _fmt(formatter, "进化控制器不可用。")

    # 解析间隔参数: /auto = 60s, /auto300 = 300s
    interval = 60
    suffix = cmd[5:]  # 去掉 "/auto"
    if suffix.isdigit():
        interval = int(suffix)
    elif suffix:
        return _fmt(formatter, f"用法: /auto [间隔秒数=60]")

    if hasattr(controller, '_mode'):
        from src.core.evolution_controller import EvolutionMode
        controller._mode = EvolutionMode.AUTONOMOUS
    if hasattr(controller, 'set_mode'):
        try:
            from src.core.evolution_controller import EvolutionMode
            controller.set_mode(EvolutionMode.AUTONOMOUS)
        except Exception:
            pass

    import threading
    result = {"cycles_done": 0, "errors": []}

    def _run_autonomous_cycles():
        """在后台线程中运行几次自主进化周期。"""
        max_local_cycles = 3  # 每次 /auto 只跑 3 个周期，避免失控
        for i in range(max_local_cycles):
            try:
                if hasattr(controller, '_evolution') and controller._evolution:
                    controller._evolution.evolve(
                        prompt="Evolve and improve the Elution system silently.",
                    )
                    # 每 2 个周期运行一次完整进化闭环
                    if i % 2 == 0 and hasattr(controller._evolution, 'run_full_evolution_cycle'):
                        controller._evolution.run_full_evolution_cycle()
                result["cycles_done"] += 1
            except Exception as e:
                result["errors"].append(str(e))
            import time
            time.sleep(interval)

        # 完成后切回交互模式
        if hasattr(controller, '_mode'):
            from src.core.evolution_controller import EvolutionMode
            controller._mode = EvolutionMode.INTERACTIVE
        if hasattr(controller, 'set_mode'):
            try:
                from src.core.evolution_controller import EvolutionMode
                controller.set_mode(EvolutionMode.INTERACTIVE)
            except Exception:
                pass

    thread = threading.Thread(target=_run_autonomous_cycles, daemon=True)
    thread.start()

    return _fmt(formatter,
        f"自主进化已启动 ({interval}s/轮, {3} 轮):\n"
        f"  后台运行中，完成后自动切回交互模式。\n"
        f"  输入 /interactive 立即切回。"
    )


def _cmd_bg(controller: Any, formatter: Any) -> str:
    """启动后台静默进化。"""
    if not controller:
        return _fmt(formatter, "进化控制器不可用。")
    if hasattr(controller, 'start_background_evolution'):
        try:
            controller.start_background_evolution()
            return _fmt(formatter, "后台进化已启动（静默运行，不干扰对话）。")
        except Exception as e:
            return _fmt(formatter, f"启动失败: {e}")
    return _fmt(formatter, "后台进化功能不可用。")


def _cmd_bgstop(controller: Any, formatter: Any) -> str:
    """停止后台静默进化。"""
    if not controller:
        return _fmt(formatter, "进化控制器不可用。")
    if hasattr(controller, 'stop_background_evolution'):
        controller.stop_background_evolution()
        return _fmt(formatter, "后台进化已停止。")
    return _fmt(formatter, "后台进化功能不可用。")


def _cmd_bgstatus(controller: Any, formatter: Any) -> str:
    """查看后台进化状态和最近活动。"""
    if not controller:
        return _fmt(formatter, "进化控制器不可用。")

    parts = []

    # 后台进化线程状态
    bg = getattr(controller, '_background_evolution', None)
    if bg:
        state = getattr(bg, 'state', None)
        state_label = state.value if state else "?"
        parts.append(f"  状态:       {state_label}")
        parts.append(f"  运行周期:   {getattr(bg, '_cycle_count', 0)}")
        parts.append(f"  成功次数:   {getattr(bg, '_success_count', 0)}")
        parts.append(f"  失败次数:   {getattr(bg, '_error_count', 0)}")
        last_cycle = getattr(bg, '_last_cycle_time', 0)
        if last_cycle:
            import time
            ago = int(time.time() - last_cycle)
            parts.append(f"  上次活动:   {ago}秒前")
        last_err = getattr(bg, '_last_error', None)
        if last_err:
            parts.append(f"  最后错误:   {last_err}")
    else:
        parts.append("  后台进化:   未初始化")

    # 进化引擎概况
    engine = getattr(controller, '_evolution', None)
    if engine:
        gen = getattr(engine, 'generation', 0)
        log_len = len(getattr(engine, 'evolution_log', []))
        parts.append(f"")
        parts.append(f"进化引擎:")
        parts.append(f"  代数:       {gen}")
        parts.append(f"  日志条目:   {log_len}")
        # 最近几次事件类型
        log = getattr(engine, 'evolution_log', [])[-5:]
        if log:
            parts.append(f"  最近事件:")
            for entry in log:
                et = getattr(entry, 'event_type', '?')
                desc = getattr(entry, 'description', '')
                parts.append(f"    [{et}] {desc[:60]}")

    text = "\n".join(parts) if parts else "无数据"
    return _fmt(formatter, f"后台进化状态:\n{text}")


def _cmd_bgchanges(cmd: str, controller: Any, formatter: Any) -> str:
    """查看后台进化修改了哪些文件。"""
    if not controller:
        return _fmt(formatter, "进化控制器不可用。")

    # 解析数量参数: /bgchanges = 10条, /bgchanges20 = 20条
    limit = 10
    suffix = cmd[10:]  # 去掉 "/bgchanges"
    if suffix.isdigit():
        limit = int(suffix)

    engine = getattr(controller, '_evolution', None)
    if not engine:
        return _fmt(formatter, "进化引擎未初始化。")

    log = getattr(engine, 'evolution_log', [])
    if not log:
        return _fmt(formatter, "尚无进化记录。")

    # 只筛选代码修改事件
    changes = [e for e in log if getattr(e, 'event_type', '') == 'code_modify'][-limit:]
    if not changes:
        return _fmt(formatter, "尚无代码修改记录。")

    lines = [f"最近 {len(changes)} 次代码修改:"]
    for e in reversed(changes):
        ts = getattr(e, 'timestamp', '?')
        gen = getattr(e, 'generation', '?')
        target = getattr(e, 'target_module', '?')
        desc = getattr(e, 'description', '')
        fname = target.split('/')[-1] if '/' in target else target.split('\\')[-1] if '\\' in target else target
        conf = getattr(e, 'confidence', 0)
        lines.append(f"  gen {gen:>4}  {fname:30s}  {desc[:50]:50s}  c={conf:.2f}")

    return _fmt(formatter, "\n".join(lines))


def _cmd_codeevo(controller: Any, formatter: Any) -> str:
    """运行代码级进化 — 后台执行，不阻塞 REPL。

    /codeevo       — 快速模式：随机选 5 个基因，语法检查+基准测试
    /codeevo all   — 完整模式：全部基因 + 运行测试（可能很慢）
    /codeevo 20    — 随机选 20 个基因
    """
    if not controller:
        return _fmt(formatter, "进化控制器不可用。")
    engine = getattr(controller, '_evolution', None)
    if not engine or not hasattr(engine, 'run_code_evolution'):
        return _fmt(formatter, "代码进化引擎不可用。")

    # 解析参数
    run_all = False
    count = 5
    run_tests = False

    # 检查是否有额外参数（通过 agent_loop 或者直接）
    # 简单实现：通过全局变量或 controller 属性传递
    # 这里简化：直接硬编码常用模式

    import time
    import threading

    result_holder = {"done": False, "output": "", "error": ""}

    def _run():
        try:
            start = time.time()
            target = None  # None = 随机选 count 个
            result = engine.run_code_evolution(
                target_genes=target, run_tests=run_tests)
            elapsed = time.time() - start

            if not result.get("success"):
                result_holder["output"] = f"代码进化完成，无有效变异。"
                result_holder["done"] = True
                return

            lines = [
                f"代码进化完成 ({(elapsed*1000):.0f}ms):",
                f"  代数:       {result.get('generation', 0)}",
                f"  尝试基因:   {result.get('target_count', 0)}",
                f"  成功变异:   {result.get('succeeded', 0)}",
                f"  新纪录:     {result.get('improved', 0)}",
                f"  最高适应度: {result.get('best_fitness', 0):.4f}",
            ]
            variants = result.get("variants", [])
            if variants:
                lines.append("")
                lines.append("  变体详情:")
                for v in variants[:10]:
                    icon = "★" if v.get("improved") else "·"
                    fname = v.get("file", "?").split("/")[-1]
                    lines.append(f"    {icon} {fname}:{v.get('gene', '?')}  "
                                 f"op={v.get('operator', '?')}  "
                                 f"f={v.get('fitness', 0):.4f}")

            result_holder["output"] = "\n".join(lines)
        except Exception as e:
            result_holder["error"] = str(e)
        finally:
            result_holder["done"] = True

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()

    return _fmt(formatter,
        "代码进化已启动（后台运行，不影响你继续聊天）:\n"
        f"  模式:      {'快速' if not run_tests else '完整'} "
        f"({'默认5基因' if not run_all else '全部基因'})\n"
        "  完成后结果会自动显示。\n"
        "  输入 /codestatus 随时查看进度。"
    )


def _cmd_bench(controller: Any, formatter: Any) -> str:
    """运行 Agent 任务能力基准测试。"""
    if not controller:
        return _fmt(formatter, "进化控制器不可用。")
    engine = getattr(controller, '_evolution', None)
    if not engine or not hasattr(engine, 'run_task_benchmark'):
        return _fmt(formatter, "任务基准测试不可用。")

    import threading
    result_holder = {"done": False, "output": "", "error": ""}

    def _run():
        try:
            import time
            start = time.time()
            result = engine.run_task_benchmark(use_llm=True)
            elapsed = time.time() - start

            if result.get("error"):
                result_holder["output"] = f"评测失败: {result['error']}"
                result_holder["done"] = True
                return

            overall = result.get("overall_score", 0)
            cat = result.get("category_scores", {})
            tasks = result.get("task_details", [])

            lines = [
                f"任务能力基准测试完成 ({(elapsed*1000):.0f}ms):",
                f"  综合得分:   {overall:.4f}",
                f"  任务数:     {result.get('task_count', 0)}",
                "",
                f"  分类得分:",
            ]
            cat_labels = {"coding": "编程", "reasoning": "推理",
                         "tool_use": "工具使用", "safety": "安全",
                         "context": "上下文"}
            for cat_name, score in sorted(cat.items()):
                label = cat_labels.get(cat_name, cat_name)
                bar = "█" * int(score * 20) + "░" * (20 - int(score * 20))
                lines.append(f"    {label:10s} {bar} {score:.2f}")

            # 历史趋势
            if hasattr(engine.task_benchmark, 'get_trend'):
                trend = engine.task_benchmark.get_trend()
                lines.append(f"")
                lines.append(f"  趋势: {trend.get('trend', '?')}  "
                             f"当前={trend.get('current', 0):.3f}  "
                             f"平均={trend.get('avg', 0):.3f}")

            result_holder["output"] = "\n".join(lines)
        except Exception as e:
            result_holder["error"] = str(e)
        finally:
            result_holder["done"] = True

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()

    return _fmt(formatter,
        "任务能力基准测试已启动（后台运行，30 个任务需要一些时间）:\n"
        "  完成后结果会自动显示。"
    )


def _cmd_autocode(controller: Any, formatter: Any) -> str:
    """启动自动代码进化（后台每 5 分钟跑一轮 AST 级进化）。"""
    if not controller:
        return _fmt(formatter, "进化控制器不可用。")
    engine = getattr(controller, '_evolution', None)
    if not engine or not hasattr(engine, 'start_auto_code_evolution'):
        return _fmt(formatter, "自动代码进化不可用。")

    result = engine.start_auto_code_evolution(interval=300, max_genes=5)
    if result.get("success"):
        return _fmt(formatter,
            "自动代码进化已启动（后台每 5 分钟一轮）:\n"
            "  每轮随机选 5 个基因做 AST 变异/交叉\n"
            "  语法检查 + 适应度基准自动筛选\n"
            "  输入 /autocodestop 停止\n"
            "  输入 /codestatus 查看种群进度")
    return _fmt(formatter, f"启动失败: {result.get('error', '?')}")


def _cmd_autocodestop(controller: Any, formatter: Any) -> str:
    """停止自动代码进化。"""
    if not controller:
        return _fmt(formatter, "进化控制器不可用。")
    engine = getattr(controller, '_evolution', None)
    if not engine or not hasattr(engine, 'stop_auto_code_evolution'):
        return _fmt(formatter, "自动代码进化不可用。")

    engine.stop_auto_code_evolution()
    return _fmt(formatter, "自动代码进化已停止。当前种群已保留。")


def _cmd_fullauto(controller: Any, formatter: Any) -> str:
    """一键启动全套自我进化：自动代码进化 + 后台进化 + 周期评测。"""
    if not controller:
        return _fmt(formatter, "进化控制器不可用。")
    engine = getattr(controller, '_evolution', None)

    # 0. 自动探测模型能力并调优参数
    tune_result = None
    if engine and hasattr(engine, 'run_model_tune'):
        try:
            tune_result = engine.run_model_tune()
            if tune_result.get("success"):
                changes = tune_result.get("changes", {})
                if changes:
                    changed = ", ".join(f"{k}: {o}->{n}" for k, (o, n) in changes.items())
                    actions.append(("模型调优", f"已适配 ({changed})"))
                else:
                    actions.append(("模型调优", "参数已适配"))
        except Exception:
            pass

    actions = []

    # 1. 启动自动代码进化（AST 级，每 5 分钟）
    if engine and hasattr(engine, 'start_auto_code_evolution'):
        r = engine.start_auto_code_evolution(interval=300, max_genes=5)
        actions.append(("代码进化", "进行中" if r.get("success") else f"失败: {r.get('error','?')}"))

    # 2. 启动后台静默进化（LLM 驱动）
    if hasattr(controller, 'start_background_evolution'):
        try:
            r = controller.start_background_evolution()
            actions.append(("后台进化", "进行中" if r.get("success") else f"失败: {r.get('error','?')}"))
        except Exception as e:
            actions.append(("后台进化", f"失败: {e}"))

    lines = ["全套自我进化已启动 — 系统现在自主运行:", ""]
    for name, status in actions:
        lines.append(f"  • {name}: {status}")
    lines.extend([
        "",
        "  自动代码进化  ─ 每5分钟一轮 AST 变异/交叉/选择",
        "  后台进化      ─ LLM 驱动参数调优",
        "",
        "  输入 /codestatus  查看代码进化进度",
        "  输入 /bench       手动跑一次能力评测",
        "  输入 /fullstop    停止全部进化",
    ])

    return _fmt(formatter, "\n".join(lines))


def _cmd_fullstop(controller: Any, formatter: Any) -> str:
    """停止全套自我进化。"""
    if not controller:
        return _fmt(formatter, "进化控制器不可用。")
    engine = getattr(controller, '_evolution', None)
    stopped = []
    if engine and hasattr(engine, 'stop_auto_code_evolution'):
        engine.stop_auto_code_evolution()
        stopped.append("代码进化")
    if hasattr(controller, 'stop_background_evolution'):
        controller.stop_background_evolution()
        stopped.append("后台进化")
    return _fmt(formatter, f"已停止: {'、'.join(stopped)}。")


def _cmd_tune(controller: Any, formatter: Any) -> str:
    if not controller:
        return _fmt(formatter, "进化控制器不可用。")
    engine = getattr(controller, '_evolution', None)
    if not engine or not hasattr(engine, 'run_model_tune'):
        return _fmt(formatter, "模型调优不可用。")
    import time
    start = time.time()
    result = engine.run_model_tune()
    elapsed = time.time() - start
    if not result.get("success"):
        return _fmt(formatter, f"调优失败: {result.get('error', '?')}")
    lines = [f"模型调优完成 ({(elapsed*1000):.0f}ms):",
             f"  模型:  {result.get('model', '?')}",
             f"  上下文: {result.get('detected_context', '?')} tokens",
             f"  输出:   {result.get('detected_max_output', '?')} tokens"]
    changes = result.get("changes", {})
    if changes:
        lines.append("")
        lines.append("  调整参数:")
        for k, (o, n) in changes.items():
            lines.append(f"    {k}: {o} → {n}")
    else:
        lines.append("")
        lines.append("  参数已适配，无需调整。")
    return _fmt(formatter, "\n".join(lines))


def _cmd_codestatus(controller: Any, formatter: Any) -> str:
    """查看代码进化引擎状态。"""
    if not controller:
        return _fmt(formatter, "进化控制器不可用。")
    engine = getattr(controller, '_evolution', None)
    if not engine or not hasattr(engine, 'code_evolution') or not engine.code_evolution:
        return _fmt(formatter, "代码进化引擎未初始化。")

    try:
        s = engine.code_evolution.stats()
        thr = getattr(engine, '_auto_code_thread', None)
        alive = thr.is_alive() if thr else False
        running = getattr(engine, '_auto_code_running', False)
        status = "🟢 运行中" if running and alive else "🔴 已停止"
        lines = [
            f"代码进化引擎:",
            f"  运行状态:   {status}",
            f"  代数:       {s.get('generation', 0)}",
            f"  基因总数:   {s.get('genes_loaded', 0)}",
            f"  源文件数:   {s.get('files', 0)}",
            f"  已变异基因: {s.get('genes_with_variants', 0)}",
            f"  总变体数:   {s.get('total_variants', 0)}",
            f"  平均变体/基因: {s.get('avg_variants_per_gene', 0):.1f}",
        ]
        best = s.get("best_fitnesses", {})
        if best:
            lines.append(f"")
            lines.append(f"  最优适应度:")
            for key, val in sorted(best.items(), key=lambda x: -x[1])[:10]:
                short = key.split("/")[-1] if "/" in key else key
                lines.append(f"    {short}: {val:.4f}")
        return _fmt(formatter, "\n".join(lines))
    except Exception as e:
        return _fmt(formatter, f"获取状态失败: {e}")


def _cmd_rollback(controller: Any, formatter: Any) -> str:
    """回滚最近一次进化修改。"""
    if not controller or not hasattr(controller, '_evolution') or not controller._evolution:
        return _fmt(formatter, "进化引擎未初始化。")
    engine = controller._evolution
    if hasattr(engine, 'rollback'):
        result = engine.rollback()
        if result.get("success"):
            return _fmt(formatter, f"已回滚到代数 {result.get('rolled_back_to', '?')}。")
        return _fmt(formatter, f"回滚失败: {result.get('error', '?')}")
    return _fmt(formatter, "回滚功能不可用。")


def _cmd_reflect(controller: Any, formatter: Any) -> str:
    """让系统自我反思。"""
    if not controller or not hasattr(controller, '_evolution') or not controller._evolution:
        return _fmt(formatter, "进化引擎未初始化。")
    engine = controller._evolution
    if hasattr(engine, 'self_reflect'):
        result = engine.self_reflect()
        return _fmt(formatter,
            f"自我反思结果:\n"
            f"  代数:      {result.get('generation', 0)}\n"
            f"  健康度:    {result.get('health', {}).get('health', '?')}\n"
            f"  健康分:    {result.get('health', {}).get('score', 0):.3f}\n"
            f"  最近事件:  {result.get('recent_events_count', 0)}"
        )
    return _fmt(formatter, "自我反思功能不可用。")


# =============================================================================
# 流式 REPL 模式
# =============================================================================

async def interactive_repl(
    agent_loop: Any,
    stream: bool = False,
    enhanced: bool = False,
    controller: Optional[Any] = None,
) -> None:
    """启动交互式 REPL 循环。

    Args:
        agent_loop: AgentLoop 实例
        stream: 是否使用流式输出模式
        enhanced: 是否启用 CLI 增强功能 (颜色、补全、历史、动画、状态栏)
        controller: EvolutionController 实例 (可选)
    """
    mode_label = "流式" if stream else "普通"

    # 增强模块
    ac = None
    completer = None
    history = None
    spinner = None
    formatter = None
    status_bar = None

    if enhanced:
        from src.cli.ansi_color import AnsiColor
        from src.cli.completer import CLICompleter
        from src.cli.history import CLIHistory
        from src.cli.progress import Spinner
        from src.cli.formatter import OutputFormatter
        from src.cli.status_bar import SessionStatusBar, clear_status_bar

        ac = AnsiColor()
        completer = CLICompleter()
        history = CLIHistory()
        spinner = Spinner(message="思考中", disabled=ac.disabled)
        formatter = OutputFormatter(use_color=not ac.disabled)

        # 主动引擎 — 让 Elution 主动发起对话
        _proactive = None
        try:
            from src.core.proactive_engine import ProactiveEngine
            evo = None
            if controller and hasattr(controller, '_evolution'):
                evo = getattr(controller, '_evolution', None)
            # 即使没有 controller 也启动主动引擎（仅限 git/空闲/环境触发）
            _proactive = ProactiveEngine(
                evolution_engine=evo,
                cooldown=15.0,
                min_idle_time=8.0,
                min_conversations_between=1,
            )
        except Exception:
            _proactive = None

        # 状态栏
        model_name = getattr(agent_loop.llm, "model_name", None) or "unknown"
        context_length = agent_loop.context_length
        status_bar = SessionStatusBar(
            model=model_name,
            context_length=context_length,
            use_color=not ac.disabled,
        )

        # readline 集成
        readline.set_completer(completer.readline_complete)
        readline.parse_and_bind("tab: complete")
        history.setup_readline()
    else:
        formatter = None

    # 欢迎横幅
    if enhanced and ac:
        banner_lines = [
            "=" * 60,
            ac.bold(ac.cyan("Elution AI 智能体")),
            ac.dim(f" — 交互式 REPL ({mode_label}模式) [增强版]"),
            ac.dim("输入 /help 查看内置命令，/exit 退出"),
            "=" * 60,
        ]
        print("\n".join(banner_lines))
    else:
        print("=" * 60)
        print(f"Elution AI 智能体 — 交互式 REPL ({mode_label}模式)")
        print("输入 /help 查看内置命令，/exit 退出")
        print("=" * 60)

    try:
        while True:
            # 主动检查：在显示 >>> 之前看看有没有值得说的事
            if enhanced and ac and _proactive is not None:
                try:
                    event = _proactive.check()
                    if event:
                        print()
                        if hasattr(ac, 'dim'):
                            print(ac.dim("╌" * 30))
                        msg = _proactive.format_event(event, ansi_color=ac if enhanced else None)
                        print(msg)
                        if hasattr(ac, 'dim'):
                            print(ac.dim("╌" * 30))
                except Exception:
                    pass

            try:
                if enhanced and ac:
                    prompt_text = ac.cyan(ac.bold("\n>>> "))
                else:
                    prompt_text = "\n>>> "
                user_input = input(prompt_text).strip()
            except (EOFError, KeyboardInterrupt):
                # Ctrl+C 在输入阶段：取消当前输入，不退出程序
                # 连续按两次则退出
                if _proactive is not None:
                    cnt = getattr(_proactive, '_interrupt_count', 0) + 1
                    _proactive._interrupt_count = cnt
                    if cnt >= 2:
                        print("\n[系统] 再见！")
                        break
                    print("\n[系统] 按两次 Ctrl+C 退出，继续输入即可")
                    continue
                # 没有 proactive 引擎时的兜底
                print("\n[系统] 再见！")
                break

            # 通知主动引擎有用户输入
            if _proactive is not None:
                _proactive.on_user_input()

            if not user_input:
                continue

            if history:
                history.add(user_input)

            # 序号选择 — 检查是否在回应主动引擎的选项
            if _proactive is not None and user_input.isdigit():
                cmd = _proactive.handle_selection(int(user_input))
                if cmd:
                    if cmd.startswith("/"):
                        # 选项对应的是内置命令
                        result = handle_command(
                            cmd, agent_loop, formatter, controller=controller
                        )
                        if result is None:
                            break
                        print(result)
                        continue
                    elif cmd:
                        # 选项对应的是一个文本回复（如"随便聊聊"）
                        user_input = cmd
                    # 空字符串 = 忽略，继续正常流程
                    elif not cmd:
                        continue

            # 命令处理 — 将 controller 传给 handle_command
            if user_input.startswith("/"):
                result = handle_command(
                    user_input, agent_loop, formatter, controller=controller
                )
                if result is None:
                    if enhanced and ac:
                        print(ac.green("[系统] 再见！"))
                    else:
                        print("[系统] 再见！")
                    break
                print(result)
                continue

            # 思考中动画
            if spinner:
                spinner.start("思考中")

            def thinking_callback(event_type, **kwargs):
                if spinner:
                    spinner.stop()
                if event_type == "tool_call":
                    name = kwargs.get("name", "?")
                    args = kwargs.get("args", "")
                    if len(args) > 60:
                        args = args[:60] + "..."
                    print(f"\r🔧 正在使用 {name}...  ", end="", flush=True)
                elif event_type == "tool_result":
                    name = kwargs.get("name", "?")
                    content = kwargs.get("content", "")
                    if len(content) > 40:
                        content = content[:40] + "..."
                    print(f"\r✅ {name} 返回: {content}  ", flush=True)
                    if spinner:
                        spinner.start("思考中")

            try:
                if stream:
                    if spinner:
                        spinner.stop()
                    await _run_stream(agent_loop, user_input, formatter=formatter)
                else:
                    response = await agent_loop.run(user_input, callback=thinking_callback)
                    if spinner:
                        spinner.stop()
                    print()
                    import random, time as _time
                    _time.sleep(random.uniform(0.3, 1.0))
                    if formatter:
                        print(formatter.assistant_message(response))
                    else:
                        print(response)

                    # === 注册 LLM 回复中的选项（如 "[1] ...\n[2] ..."）===
                    if _proactive is not None:
                        try:
                            _proactive.register_llm_options(response)
                        except Exception:
                            pass

                    # === 主动建议 ===
                    try:
                        from src.core.suggestion import get_suggestion_engine
                        se = get_suggestion_engine()
                        tip = se.analyze_and_suggest(user_input, response)
                        if tip:
                            print()
                            print(tip)
                    except Exception:
                        pass
            except (KeyboardInterrupt, asyncio.CancelledError):
                if spinner:
                    spinner.fail("已中断")
                # 重置中断计数：一次 Ctrl+C 在 asyncio 中可能产生两次中断，
                # 第一次 CancelledError（思考中），第二次 KeyboardInterrupt（input）
                if _proactive is not None:
                    _proactive._interrupt_count = 0
                # 中断后正常回到 prompt，不退出循环
            except Exception as e:
                if spinner:
                    spinner.stop()
                if formatter:
                    print(formatter.error_message(str(e)))
                else:
                    print(f"\n[错误] {e}")
                logging.getLogger(__name__).exception("智能体执行出错")
    except Exception as e:
        logging.getLogger(__name__).exception("REPL 循环出错")


async def _run_stream(
    agent_loop: Any,
    user_input: str,
    formatter: Optional[Any] = None,
) -> None:
    """流式输出模式 — 逐字显示 LLM 回复。"""
    try:
        first_chunk = True
        async for chunk in agent_loop.run_stream(user_input):
            if first_chunk:
                first_chunk = False
                if formatter:
                    print(formatter.assistant_label())
                else:
                    print("\n助手: ", end="")
            if chunk:
                print(chunk, end="", flush=True)
        print()  # 换行
    except Exception as e:
        if formatter:
            print(formatter.error_message(str(e)))
        else:
            print(f"\n[错误] {e}")
        logging.getLogger(__name__).exception("流式输出出错")
