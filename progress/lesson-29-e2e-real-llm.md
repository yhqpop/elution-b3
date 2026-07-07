---
title: "进度：第29讲 真实LLM端到端联调"
date: 2026-06-25
tags: [elution, progress, lesson-29]
status: completed
---

# 进度：第29讲 真实LLM端到端联调

## 状态

- **阶段**: Phase 8a
- **状态**: ✓ 已完成
- **完成日期**: 2026-06-25

## 代码产出

- `tests/test_e2e_real_llm.py`: 12 个真实 LLM 端到端测试

## 验证链路

完整链路已验证: AgentLoop → OpenAIClient → 真实 LLM (Qwen3.6-27B) → 技能匹配 → 会话持久化 → 跨会话恢复

## 测试覆盖

### 1. 连通性 (3 个)
- `test_basic_chat` — 基础聊天,验证 content/reasoning/usage 返回
- `test_streaming` — 流式输出验证
- `test_summarize` — 摘要功能验证

### 2. AgentLoop + LLM (2 个)
- `test_single_turn` — 单轮问答,验证关键词匹配
- `test_conversation_memory` — 多轮对话记忆,第二轮能引用第一轮内容

### 3. 技能系统 + LLM (2 个)
- `test_skill_match_inject` — 技能匹配和上下文注入
- `test_skill_with_real_llm` — 技能上下文驱动 LLM 回答

### 4. 会话持久化 + LLM (2 个)
- `test_save_and_resume` — 保存会话 → 恢复 → 能回忆之前信息
- `test_session_list_and_metadata` — 会话管理 CRUD

### 5. 模板引擎 + LLM (2 个)
- `test_template_system_prompt` — 模板渲染系统提示 → 驱动 LLM
- `test_template_with_skill_context` — 模板中包含技能上下文

### 6. 完整端到端 (1 个)
- `test_full_pipeline` — 用户提问 → 技能匹配 → LLM 回答 → 保存 → 恢复继续

## 关键发现

- 本地 Qwen3.6-27B 是 reasoning 模型,大量 token 消耗在 reasoning 字段
- `max_tokens` 需设为 1024 (256 不够),否则 content 被截断为空
- AgentLoop.run() 返回 `str` 不是 `dict`
- 必须用 `llm_client=` 参数构造 AgentLoop
- pytest-asyncio 模式下不能用 `asyncio.get_event_loop().run_until_complete()` (event loop 冲突)

## 测试统计

- 真实 LLM 测试: 12/12 全绿
- 全量回归: **506/506 全绿** (2 flaky 已知,单独运行通过)
