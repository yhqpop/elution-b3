---
title: "第 7 讲 — 端到端集成测试与适配层"
tags: [elution, agent, integration-test]
date: 2026-06-25
status: completed
links: [[lesson-05-agent-loop-compression], [lesson-06-tool-modules]]
---

# 第 7 讲 — 端到端集成测试

## 7.1 Mock LLM 设计

集成测试需要一个可控的 LLM 模拟器：

```python
class MockLLM:
    def __init__(self, responses=None, fail_count=0):
        self.responses = responses or [{"content": "OK", "tool_calls": []}]
        self.fail_count = fail_count  # 前 N 次抛出 413 错误
        self.idx = 0
        self.call_count = 0

    async def chat(self, system, messages, tools):
        self.call_count += 1
        if self.fail_remaining > 0:
            self.fail_remaining -= 1
            raise Exception("HTTP 413: context length exceeded")
        resp = self.responses[self.idx]
        self.idx += 1
        return resp

    async def summarize(self, text):
        return f"[summary: {len(text)} chars]"
```

设计要点:
- **可编程响应序列** — 按索引顺序消耗，模拟多轮对话
- **故障注入** — `fail_count` 控制 413 错误次数，测试错误恢复路径
- **调用计数** — 验证 Agent Loop 的 LLM 调用次数是否符合预期

## 7.2 测试矩阵 (8 项)

| # | 测试项 | 覆盖场景 |
|---|--------|----------|
| 1 | Registry 完整列表 | 4 个内置工具注册、schema 格式验证 |
| 2 | 简单对话 | 无工具单轮对话、基本消息流 |
| 3 | Terminal 工具 | LLM → tool_call → execute → tool_result → LLM 完整链 |
| 4 | write/read 链 | 连续两个工具调用、文件 IO 持久化 |
| 5 | search_files | 正则搜索、路径限定、结果过滤 |
| 6 | 压缩触发 | 125K tokens → 压缩 → 53K tokens |
| 7 | 413 恢复 | 连续 2 次 413 → 压缩 → 第 3 次成功 |
| 8 | 多轮端到端 | 3 轮对话、2 轮工具、1 轮问答、上下文累积 |

## 7.3 适配层问题与解决

### 7.3.1 PromptBuilder 类适配

**问题**: `agent_loop.py` import `PromptBuilder` 类，但 `prompt_builder.py` 只导出函数 `build_system_prompt()`。

**解决**: 在 `prompt_builder.py` 末尾添加类包装器:

```python
class PromptBuilder:
    def __init__(self, config=None, memory=None, tools=None):
        self.config = config or {}
        self.memory = memory
        self.tools = tools

    def build(self, conversation_history, **kwargs):
        return build_system_prompt(
            config=self.config, memory=self.memory,
            tools=self.tools, history=conversation_history, **kwargs
        )
```

### 7.3.2 MemoryManager 适配层

**问题**: `agent_loop.py` 期望 `MemoryManager` 类，但模块只有 `MemoryStore`。

**解决**: 新建 `memory_manager.py`，桥接两个接口:

```python
class MemoryManager:
    def __init__(self, config=None, vault_path=None, llm=None):
        self.store = MemoryStore(base_dir=vault_path, config=config)

    async def prefetch(self, user_message):
        return self.store._search(user_message)

    async def sync(self, user_message, agent_reply):
        self.store._auto_save()
        return True
```

### 7.3.3 同步/异步摘要包装器

**问题**: Compressor 需要同步 `Callable[[str], str]`，但 LLM 是 async。在运行中的事件循环中 `future.result()` 会死锁。

**解决**: 运行时检测 + 分支策略:

```python
def summarize_sync(text):
    try:
        loop = asyncio.get_running_loop()
        # 有运行中的循环 → 退回确定性摘要
        return None
    except RuntimeError:
        # 无循环 → 直接 asyncio.run()
        return asyncio.run(_do_summarize(text))
```

## 7.4 关键 Bug 修复记录

| Bug | 原因 | 修复 |
|-----|------|------|
| `ImportError: relative import beyond package` | `src/` 缺少 `__init__.py` | `touch src/__init__.py` |
| `No module named 'core'` | 测试 import 路径错误 | 改为 `from src.core.agent_loop` |
| `No module named 'tool_registry'` | agent_loop 引用了错误的文件名 | 改为 `from ..tools.registry` |
| `tools.terminal` 找不到 | registry 硬编码 `tools.terminal` 而非 `src.tools.terminal` | 统一前缀 |
| 压缩死锁 | `run_coroutine_threadsafe().result()` 阻塞事件循环 | 运行时检测 + 分支策略 |

## 7.5 验证结果

```
测试结果: 8/8 通过
```

- 工具注册: 4/4 (read_file, search_files, terminal, write_file)
- 简单对话: LLM 调用 1 次, 236 tokens
- Terminal 工具: 2 次 LLM 调用, 4 条历史消息
- 工具链: 3 次 LLM 调用, 文件创建+读取完整验证
- 压缩触发: 125K → 53K tokens (56% 压缩率)
- 413 恢复: 2 次失败 + 2 次压缩 = 成功恢复
- 多轮端到端: 5 次 LLM 调用, 10 条消息, 1066 tokens

## 7.6 经验教训

1. **模块路径一致性**: 所有内部 import 使用 `src.` 前缀，避免运行时找不到模块
2. **接口契约先行**: Agent Loop 期望什么接口，模块就提供对应类——适配器是必须的
3. **压缩器同步约束**: Compressor 内部是纯同步逻辑，async LLM 必须在边界处包装
4. **事件循环陷阱**: `asyncio.get_running_loop()` 是检测死锁风险的最佳实践
5. **Mock 设计**: 故障注入是测试错误恢复路径的唯一可靠方法
