---
title: "第21讲 LLM 异步摘要压缩"
date: 2026-06-25
tags: [elution, note, lesson-21]
---

# 第21讲 LLM 异步摘要压缩

## 学习目标

改造 ContextCompressor，使其支持真实 LLM 摘要，而非仅确定性回退摘要。

## 核心问题

原来的 `compress()` 是同步方法，`_build_summarizer_fn()` 在异步上下文中无法阻塞调用 LLM，所以总是退回确定性摘要。

## 解决方案：LLMCompressor

创建独立的 `LLMCompressor` 类，提供异步摘要能力：

### 双模式摘要

```python
# 模式 1: LLM.summarize() — 直接传入文本
try:
    summary = await self.llm.summarize(text)
except (AttributeError, NotImplementedError):
    # 模式 2: LLM.chat() — 构造对话格式
    response = await self.llm.chat(messages=[...], ...)
    summary = response["content"]
```

### 压缩流程

```
compress_async(messages, existing_summary)
  ├─ prune_tool_results()     # 剪枝中间的工具结果
  ├─ split_head_middle_tail() # head(保护) / middle(压缩) / tail(保护)
  ├─ middle 为空? → 返回原消息 + 零节省统计
  ├─ 构造摘要 prompt (含已有摘要合并)
  ├─ await LLM.summarize(text)
  │   └─ 失败 → 确定性回退摘要
  └─ assemble_compressed(head + summary + tail)
```

### 已有摘要合并

```
第二次压缩时:
  existing_summary = "## Historical Task\n- 已完成 X"

摘要 prompt:
  "Please merge the following conversation turns into the existing summary.
   Preserve important details from the previous summary while adding new info."
```

### AgentLoop 集成

```python
class AgentLoop:
    def __init__(self, ...):
        # 自动创建 LLM 压缩器
        if self.compression_enabled:
            self.llm_compressor = LLMCompressor(
                llm_client=llm_client,
                compressor=self.compressor,
            )

    async def _maybe_compress(self):
        if self.llm_compressor:
            return await self.llm_compressor.compress_async(...)
        # 降级: 同步确定性摘要
        return self.compressor.compress(...)
```

### 降级链

```
LLM.summarize() → LLM.chat() → 确定性摘要
   (最佳)           (良好)        (保底)
```

## 关键设计决策

1. **独立 LLMCompressor 类** — 不侵入 ContextCompressor，保持向后兼容
2. **async compress_async()** — 原生异步，无需线程池包装
3. **三级降级** — summarize → chat → 确定性摘要
4. **已有摘要合并** — 多次压缩不丢失历史上下文
5. **工具结果剪枝** — 在压缩前清理冗余工具输出
6. **Token 预算截断** — 摘要不超过 max_summary_tokens

## 逆向来源

- Hermes: `src/core/compressor.py` 同步压缩 + 确定性摘要
- Hermes: `src/core/agent_loop.py` `_maybe_compress()` 调用
- 改造思路: 异步 LLM 摘要 + 结构化 prompt + 降级链
