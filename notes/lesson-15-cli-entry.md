---
title: "第15讲 CLI 交互入口"
date: 2026-06-25
tags: [elution, note, lesson-15]
---

# 第15讲 CLI 交互入口

## 学习目标

让 Elution 智能体可通过命令行交互，支持配置加载、多轮对话、内置命令。

## 核心设计

### 两种运行模式

1. **交互式 REPL 模式** (--interactive / -i)
   - 多轮对话，每次输入后调用 AgentLoop.run()
   - 内置命令以 / 开头: /exit, /reset, /stats, /memory, /help
   - 对话历史维护在 REPL 层，/reset 清空

2. **非交互模式** (--prompt / -p)
   - 单次 prompt 输入，输出回复后退出
   - 适合脚本集成和 CI 场景

### 配置加载优先级

```
默认值 < 配置文件 < 命令行参数
```

- 默认值: max_turns=50, context_length=131072, compression_enabled=True
- 配置文件: JSON (.json) 或 YAML (.yaml/.yml)
- 命令行参数: 最高优先级，覆盖所有

### MockLLM

内置模拟 LLM，无需真实 API 即可运行：

```python
llm = MockLLM(reply="模拟回复")
# 返回格式: {"content": reply, "tool_calls": [], "prompt_tokens": len(msgs)}
```

支持自定义回复文本和 summarize 方法。

### 内置命令

| 命令 | 功能 |
|------|------|
| /exit | 退出 REPL |
| /reset | 重置会话 (清空对话历史) |
| /stats | 显示会话统计 (消息数、token 估算、压缩次数) |
| /memory | 显示当前记忆快照 |
| /help | 显示帮助信息 |

### 与 AgentLoop 集成

```python
from src.cli import MockLLM
from src.core.agent_loop import AgentLoop

llm = MockLLM()
agent = AgentLoop(llm_client=llm, config={...})
result = asyncio.run(agent.run("用户问题"))
```

CLI 层负责：
- 参数解析 → 配置构建 → AgentLoop 实例化
- REPL 循环 → agent.run() → 显示回复
- 内置命令 → agent.reset() / agent.get_stats() / agent.memory.get_snapshot()

## 关键收获

1. **CLI 层是用户与智能体之间的桥梁** — 不改变核心逻辑，只做适配
2. **MockLLM 让测试和演示不需要真实 API** — 降低开发门槛
3. **配置优先级设计让使用灵活** — 简单场景用默认值，复杂场景用配置文件
4. **内置命令是 REPL 的导航系统** — 让用户了解当前状态并控制会话

## 与 Hermes 对比

| 特性 | Hermes | Elution CLI |
|------|--------|-------------|
| 参数解析 | argparse + config.yaml | argparse + JSON/YAML |
| 配置优先级 | 默认 < config.yaml < CLI | 默认 < 配置文件 < CLI |
| 交互模式 | REPL | REPL |
| 内置命令 | /new, /reset, /stats 等 | /exit, /reset, /stats, /memory, /help |
| Mock 模式 | 无 | --mock 标志 |

## 下一步

- Phase 2d: Agent Loop 集成模板引擎 (lesson-16)
- Phase 3: 真实 LLM 集成 (OpenAI API / Ollama)
