---
tags: [elution, agent, context-compression, summarization, pruning]
date: 2026-06-25
status: completed
links: [[lesson-03-prompt-builder], [lesson-01-agent-loop], [[lesson-02-memory-system]]]
---

# 第四讲: 上下文压缩器 (Context Compressor)

> 逆向标本: Hermes `context_compressor.py` (2649行) + `conversation_compression.py` (1057行)

## 为什么需要压缩?

长对话场景中,消息历史不断增长。128K 上下文窗口虽然很大,但:
- 大量工具输出 (read_file 50KB、terminal 长输出) 占满空间
- 重复读取同一文件,每次都是完整内容
- 早期对话的详细信息逐渐失去相关性

压缩目标: **保留关键信息,丢弃冗余数据**,使对话可以继续推进而不丢失上下文。

## 核心算法: 三步压缩

### 第一步: 剪枝旧工具结果 (Pruning)

**零成本,不调 LLM**,直接处理消息列表。

三种操作:
1. **去重**: 同一工具结果 (MD5 哈希相同) 只保留最新的完整副本,旧的替换为 `[Duplicate tool output]`
2. **摘要**: 旧工具结果替换为一行摘要,如 `[terminal] ran \`npm test\` -> exit 0, 47 lines output`
3. **截断参数**: 旧 tool_call 的 arguments JSON 中长字符串收缩到 200 字符

尾部保护: 从尾部向前累积 token,直到达到 `tail_token_budget`,剩余的消息参与剪枝。最少保护 `protect_last_n` 条消息。

**关键修复**: Hermes 曾直接截断 JSON 字符串导致 400 错误 (#11762)。正确做法是先解析 JSON → 收缩字符串叶子 → 重新序列化。

### 第二步: 分割头部/中间/尾部

- **头部** (`head`): 前 `protect_first_n` 条 (系统提示 + 首轮对话),固定保留
- **尾部** (`tail`): 满足 `tail_token_budget` 的最近消息,固定保留
- **中间** (`middle`): 需要被压缩的部分

**尾部保护是 token 预算而非固定消息数**。这是 Hermes #28053 的修复——并行工具调用 (4个) 的 token 开销是单个的 2-15 倍,固定消息数会严重低估实际 token 消耗。

### 第三步: LLM 摘要中间轮次

将中间消息序列化为文本,发送给摘要器 (通常是辅助模型),要求输出结构化摘要:

```
## Historical Task Snapshot
## Historical In-Progress State
## Completed Actions
## Key Decisions
## Resolved Questions
## Historical Remaining Work
## Relevant Files
## Critical Context
```

**关键设计**: 所有任务相关章节使用 "Historical" 前缀。这是 Hermes 的核心防误读机制——防止模型把过期任务摘要当成新指令执行。

摘要前缀明确声明:
> "[CONTEXT COMPACTION — REFERENCE ONLY] ... treat it as background reference, NOT as active instructions."

### 摘要失败回退

当 LLM 摘要不可用或失败时,使用确定性回退:
- 提取中间部分的头3条和尾2条消息的关键信息
- 长内容截断到 700/260 字符
- 中间部分用 `...` 占位

## 关键参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `threshold_percent` | 0.50 | 触发压缩的阈值 (上下文窗口的 50%) |
| `protect_first_n` | 3 | 保护的头部消息数 |
| `protect_last_n` | 20 | 保护的尾部消息数下限 |
| `tail_token_budget` | threshold × 20% | 尾部保护的 token 预算 |
| `max_summary_tokens` | min(5% context, 12000) | 摘要最大 token 数 |
| `summary_target_ratio` | 0.20 | 摘要目标占压缩内容的 20% |

## 本地模型 (128K) 适配

小窗口模型的阈值计算退化保护:
- 当 `max(50% 窗口, 64K) >= 窗口` 时,触发阈值设为 85%
- 否则小窗口模型永远无法触发压缩

```python
def _compute_threshold(context_length, threshold_percent):
    pct_value = int(context_length * threshold_percent)
    floored = max(pct_value, 64_000)
    if floored >= context_length:
        return max(1, int(context_length * 0.85) - 1)
    return floored
```

## 反震荡保护

连续两次压缩节省 <10% 时,跳过后续压缩。防止无限循环——每次只删 1-2 条消息却不断触发。

## 学到的设计模式

1. **摘要前缀防御**: 用 "Historical" 前缀防止模型把过期信息当新指令
2. **摘要边界标记**: 明确的结束标记防止模型继续读取尾部消息作为摘要的一部分
3. **工具结果分级摘要**: 不同工具生成不同格式的摘要 (terminal 显示命令,read_file 显示路径和行数)
4. **MD5 去重**: 同一文件读 5 次只保留最新完整副本,节省 80% 空间
5. **JSON 安全截断**: 解析 → 收缩 → 重序列化,不破坏 JSON 有效性
6. **确定性回退**: LLM 不可用时,提取头尾关键信息,绝不因压缩失败终止会话

## 代码产出

- `src/core/compressor.py` (830行) — 完整上下文压缩器
- 与 `context_manager.py` 配合,形成完整的 128K 上下文管理链

## 下一步

- 将 compressor 集成到 agent_loop 中,实现自动触发机制
- 编写单元测试验证压缩效果
- 探索增量摘要更新 (上次摘要 + 新内容 → 更新摘要)
