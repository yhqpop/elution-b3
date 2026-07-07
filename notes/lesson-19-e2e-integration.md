---
title: "第19讲 端到端集成测试"
date: 2026-06-25
tags: [elution, note, lesson-19]
---

# 第19讲 端到端集成测试

## 学习目标

验证 Elution 完整链路：从用户输入到 LLM 回复再到记忆同步的全流程。

## 端到端测试设计原则

1. **MockLLMClient 驱动**: 预设响应序列，验证各组件是否正确交互
2. **真实组件**: 使用真实的 AgentLoop、ToolRegistry、MemoryManager
3. **断言交互点**: 不只断言最终结果，还断言中间状态（调用历史、对话历史）

## 测试场景

### 基础链路

```python
llm = MockLLMClient(responses=[{"content": "你好！"}])
agent = AgentLoop(llm_client=llm, config={"max_turns": 5})
result = asyncio.run(agent.run("测试消息"))

# 验证: 消息到达 LLM、系统提示构建、回复返回、历史更新
```

### 工具调用链路

```python
# LLM 返回 tool_calls → ToolRegistry 执行 → 结果反馈 → 第二轮 LLM
llm = MockLLMClient(responses=[
    {"content": "让我查一下", "tool_calls": [...], "finish_reason": "tool_calls"},
    {"content": "找到了 test.py"},
])
assert llm.get_call_count() == 2  # 两轮调用
```

### 流式链路

```python
async for chunk in agent.run_stream("测试"):
    print(chunk, end="", flush=True)  # 逐字输出
# 完成后自动更新历史
```

## 经验教训

1. **ToolCall 兼容性**: LLM 层和工具层之间需要统一数据格式或适配器
2. **端到端测试价值**: 单元测试覆盖组件，端到端覆盖交互——两者互补
3. **Mock 响应序列**: MockLLMClient 的 responses 列表按调用顺序消费，精确控制测试场景
4. **断言中间状态**: 用 `llm.get_last_call()` / `llm.get_call_count()` 验证交互而非只看结果
