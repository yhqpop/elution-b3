---
title: "第1讲：Agent 核心架构"
date: 2026-06-24
tags:
  - elution
  - lesson-01
  - agent-loop
  - architecture
  - core
phase: 1
---

# 第1讲：Agent 核心架构

## 逆向目标

拆解 Hermes Agent 的核心架构：对话循环、组件编排、错误恢复策略。

## Hermes 核心架构

Hermes 的智能体架构是分层设计：

```
用户输入
  │
  ▼
AgentLoop.run()
  ├── PromptBuilder — 构建系统提示
  ├── MemoryManager — 检索相关记忆
  ├── ContextManager — 128K 上下文管理
  │     └── Compressor — 三步压缩
  ├── ToolRegistry — 工具调度
  │     ├── get_schemas() → LLM
  │     └── execute(tool_calls) → 结果注入
  ├── LLM Provider — 模型调用
  └── AgentCoordinator — Multi-Agent 并行/串行
        └── AgentPool — 子智能体池
```

## 核心组件

### AgentLoop (src/core/agent_loop.py, 362行)

对话循环核心，负责编排所有组件：

```python
class AgentLoop:
    def __init__(self, llm_client, config):
        self.prompt_builder = PromptBuilder()
        self.memory = MemoryManager()
        self.tools = ToolRegistry()
        self.compressor = ContextCompressor(...)

    async def run(self, user_message) -> str:
        # 1. 构建系统提示
        # 2. 检索记忆
        # 3. 添加用户消息
        # 4-7. 迭代循环 (含压缩预检 + 工具执行)
```

关键设计：
- 每轮 LLM 调用前执行压缩预检
- 支持工具调用 → 执行 → 反馈 → 重新调用
- 达到最大轮次时触发压缩重试
- 413/上下文溢出时强制压缩重试

### MemoryStore (src/memory/memory_store.py, 434行)

持久化记忆存储，双态分离设计：

1. **系统提示快照 (frozen)** — 会话开始时冻结，全程不变，保持 prefix cache 稳定
2. **运行时活态 (live)** — 随工具调用实时更新，立即持久化到磁盘

核心特性：
- 字符预算限制 (memory 2200, user 1375)
- 原子写入 (临时文件 + os.replace)
- 子串匹配 (LLM 友好，无需记住随机 ID)
- 批量操作 (apply_batch)，一次性完成清理+添加
- 外部漂移检测 (.bak 快照)
- 安全扫描 (提示注入防御)

### ContextManager (src/core/context_manager.py)

128K 上下文动态管理：
- 滑动窗口策略
- 关键信息优先级保留
- 语义压缩与自动截断
- 压缩阈值 50%，目标压缩比 20%

### PromptBuilder (src/prompt/prompt_builder.py)

系统提示构建器，三态分离：
- 固定部分 (模型指令)
- 动态部分 (工具 schema、技能列表)
- 上下文部分 (记忆注入)

### ToolRegistry (src/tools/registry.py)

注入式工具注册表：
- 不依赖全局单例
- 支持多 Registry 实例
- 自注册模式 (get_register_fn)
- AST 扫描自动发现工具

## 设计决策

1. **分层架构** — 组件解耦，可独立替换
2. **异步优先** — AgentLoop 使用 async/await
3. **压缩集成** — 预检 + 响应后 + 错误恢复三入口
4. **双态记忆** — 快照稳定 + 活态实时更新
5. **字符预算** — 而非 token 预算，模型无关
6. **子串匹配** — LLM 友好的记忆操作

## 关键代码路径

```
agent_loop.py
  ├── prompt_builder.py
  ├── memory_manager.py
  │     └── memory_store.py
  ├── compressor.py
  └── registry.py
        ├── terminal.py
        ├── file.py
        ├── patch.py
        └── web_search.py
```

## 下一步

- lesson-02: 记忆系统与工具注册逆向
- lesson-03: Prompt 构建器详解
