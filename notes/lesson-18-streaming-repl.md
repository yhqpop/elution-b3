---
title: "第18讲 流式 REPL 输出"
date: 2026-06-25
tags: [elution, note, lesson-18]
---

# 第18讲 流式 REPL 输出

## 学习目标

实现 CLI 逐字流式输出，让用户实时看到模型思考过程。

## 架构设计

### 三层流式管道

```
用户输入 → AgentLoop.run_stream() → LLM.stream_chat() → 逐字 yield → REPL 实时打印
```

### AgentLoop.run_stream() 流程

1. 构建系统提示 + 检索记忆（同普通 run）
2. 工具调用阶段：用普通 chat()，不流式
3. 最终文本回答：调用 LLM.stream_chat() 逐 chunk yield
4. 完成后自动写入历史 + 同步记忆

### REPL 模块拆分

将 REPL 逻辑从 cli.py 拆分为独立 `repl.py`：

```python
# repl.py
async def interactive_repl(agent_loop, stream=False): ...
async def non_interactive_stream(agent_loop, prompt): ...
def handle_command(cmd, agent_loop): ...
```

### CLI 路由

```python
# cli.py main()
if args.interactive:
    asyncio.run(repl_interactive(agent, stream=args.stream))
elif args.prompt:
    if args.stream:
        asyncio.run(repl_stream(agent, args.prompt))
    else:
        non_interactive_run(agent, args.prompt)
```

### 流式降级策略

```python
if hasattr(agent_loop.llm, "stream_chat"):
    # 正常流式
    async for chunk in llm.stream_chat(...):
        yield chunk
else:
    # 降级为普通模式
    response = await llm.chat(...)
    yield response.content
```

## 使用方式

```bash
# 交互式流式 REPL
python main.py --mock --stream

# 单次流式 prompt
python main.py --mock --prompt "你好" --stream

# 真实 LLM 流式
python main.py --model gpt-4o --api-key sk-xxx --stream
```

## 经验教训

1. **AsyncIterator 类型提示**: Python 3.12 需要 `from typing import AsyncIterator`
2. **工具调用不兼容流式**: OpenAI 流式 API 不支持 tool_calls，需要在工具调用阶段用普通 chat
3. **REPL 拆分**: cli.py 不应包含 REPL 循环逻辑，应拆为独立模块
4. **流式错误处理**: 需要捕获 RuntimeError/网络错误并返回友好提示
