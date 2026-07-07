---
title: "第 12 讲：Agent Loop 全工具集成 — 端到端验证"
date: 2026-06-25
tags:
  - elution
  - lesson
  - agent-loop
  - integration
  - e2e-testing
status: complete
links:
  - "[[第 11 讲：search_files 工具]]"
  - "[[项目进度总览]]"
---

## 核心目标

验证 Agent Loop 能够完整调用全部 7 个已注册工具，确认工具调用链路从 LLM → Registry → 工具执行 → 结果返回 → 下一轮 LLM 的全流程正确性。

## 新增测试 (4 个)

### TEST 9: Patch 工具集成

- Agent Loop 调用 `patch` (REPLACE 模式) 修改文件内容
- 验证：文件内容被实际修改，旧字符串消失，新字符串出现
- 调用链：patch → read_file (验证) → 最终回答 (3 轮 LLM 调用)

### TEST 10: Web Search 集成

- Agent Loop 调用 `web_search` 执行网络搜索
- 验证：工具结果正确注入对话历史
- 调用链：web_search → 最终回答 (2 轮 LLM 调用)

### TEST 11: Web Extract 集成

- Agent Loop 调用 `web_extract` 提取网页内容
- 验证：工具结果正确注入对话历史
- 调用链：web_extract → 最终回答 (2 轮 LLM 调用)

### TEST 12: 全工具 E2E (7 工具依次调用)

**工具序列：**
1. `terminal` — `mkdir -p /tmp/elution_e2e`
2. `write_file` — 写入测试文件
3. `read_file` — 读取文件验证
4. `patch` — 修改文件内容
5. `search_files` — 内容搜索
6. `web_search` — 网络搜索
7. `terminal` — 清理临时文件

**验证指标：**
- LLM 总调用：8 次 (7 工具 + 1 最终回答)
- 工具结果数：7
- 对话消息数：16 (user + 7×[assistant+tool] + assistant)
- Token 估算：~918

## Registry 完整状态

```
注册工具 (7 个):
  1. patch        — 文件精确编辑 (9 策略模糊匹配)
  2. read_file    — 文件读取 (分页/截断)
  3. search_files — 内容/文件名搜索 (ripgrep)
  4. terminal     — 终端命令执行
  5. web_extract  — 网页内容提取
  6. web_search   — DuckDuckGo 搜索
  7. write_file   — 文件写入 (覆盖)
```

## 测试结果总览

| 测试 | 描述 | 状态 |
|------|------|------|
| TEST 1 | 简单对话 (无工具) | ✓ |
| TEST 2 | terminal 工具调用 | ✓ |
| TEST 3 | write_file → read_file 链 | ✓ |
| TEST 4 | search_files | ✓ |
| TEST 5 | 压缩触发 (长上下文) | ✓ |
| TEST 6 | 413 错误 → 压缩重试 | ✓ |
| TEST 7 | Registry 完整列表 (7 工具) | ✓ |
| TEST 8 | 多轮对话 + 工具 + 记忆 | ✓ |
| TEST 9 | Patch 工具集成 | ✓ |
| TEST 10 | Web Search 集成 | ✓ |
| TEST 11 | Web Extract 集成 | ✓ |
| TEST 12 | 全工具 E2E (7 工具) | ✓ |

**总计: 12/12 通过**

## 关键发现

1. **工具结果注入**：每个工具调用产生 2 条历史消息 (assistant 含 tool_calls + tool 结果)
2. **压缩与工具兼容**：压缩触发后工具调用链路正常，无状态丢失
3. **7 工具全链路**：从终端执行到网络搜索，所有工具在 Agent Loop 中表现一致

## 下一步

进入 Phase 2：Prompt 模板引擎 + 技能系统 (SKILL.md)