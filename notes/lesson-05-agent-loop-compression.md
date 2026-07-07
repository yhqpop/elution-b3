---
title: "第5讲 Agent Loop 集成上下文压缩"
tags: [elution, agent, loop, compression, integration]
date: 2026-06-25
status: completed
module: src/core/agent_loop.py
links: [[lesson-04-context-compressor], [lesson-03-prompt-builder]]
---

# 第5讲: Agent Loop 集成上下文压缩

## 逆向目标

Hermes `conversation_loop.py` 中的压缩触发机制。

## 核心发现

Hermes 压缩触发有 **三个入口**:

| 入口 | 时机 | 触发条件 |
|------|------|----------|
| **预检 (preflight)** | LLM 调用前 | `should_compress(current_tokens)` |
| **响应后 (post-response)** | 收到 LLM 响应后 | `update_from_response(usage_dict)` |
| **错误恢复 (error recovery)** | 413/溢出错误时 | 强制压缩 + 重试 |

## 关键设计决策

### 1. 预检压缩 — 主动防御
```python
# 每轮 LLM 调用前检查
if self.compression_enabled:
    self.conversation_history, stats = await self._maybe_compress()
```
- 避免发送超过窗口上限的 payload
- 比错误恢复更高效 (不浪费 API 调用)

### 2. 错误恢复 — 被动兜底
```python
while compression_attempts <= MAX_COMPRESSION_ATTEMPTS:
    response = await self.llm.chat(...)
    # 413/溢出 → 压缩 → 重试
```
- `MAX_COMPRESSION_ATTEMPTS = 3` (与 Hermes 一致)
- 溢出关键词: `413`, `payload too large`, `context_overflow`, `max tokens`

### 3. 压缩后重置 — 避免重复触发
- 压缩成功后,`_ineffective_count` 重置为 0
- 连续两次节省 <10% 时跳过压缩 (反震荡)

### 4. 轮次耗尽恢复
```python
async def _handle_turn_exhaustion(self, user_message: str):
    # 压缩历史 → 用压缩后的历史重试一轮
```
- 达到 `max_turns` 时,先压缩再给一次机会
- 而不是直接报错

## 集成架构

```
run(user_message)
  ├── 构建系统提示
  ├── 检索记忆
  ├── 添加用户消息
  └── 核心迭代循环 (max_turns 轮)
        ├── [压缩预检] ← 新增
        │     └── should_compress()? → compress()
        ├── 调用 LLM (含压缩重试) ← 新增
        │     └── 413/溢出? → 压缩 → 重试
        ├── 无工具调用? → 返回最终答案 + 同步记忆
        └── 有工具调用? → 执行 → 添加结果 → 回到循环头
```

## 代码变更

- `agent_loop.py`: 127行 → 273行 (+146行)
- 新增 `_maybe_compress()`: 预检压缩
- 新增 `_call_llm()`: 含压缩重试的 LLM 调用
- 新增 `_handle_turn_exhaustion()`: 轮次耗尽恢复
- 新增 `get_stats()`: 会话统计查询

## 与 compressor.py 的交互

```
AgentLoop                          ContextCompressor
─────────                          ─────────────────
  │
  ├── should_compress(tokens) ───> │
  │       <─── True/False ─────── │
  │
  ├── compress(messages, fn) ───> │
  │       <─── (messages, stats) ──│
  │
  └── reset() ──────────────────> │
```

## 关键经验

1. **预检优于错误恢复**: 在发送前检查 token 数,避免 413 错误
2. **重试必须有上限**: `MAX_COMPRESSION_ATTEMPTS = 3`,防止无限循环
3. **压缩函数可配置**: `summarizer_fn` 支持 LLM 摘要或确定性回退
4. **反震荡机制**: 连续无效压缩时自动跳过,节省资源

## 下一步

压缩器已集成到 Agent Loop。下一讲方向:
- 具体工具模块实现 (file, terminal, search)
- 端到端集成测试
- Multi-Agent 协调模块
