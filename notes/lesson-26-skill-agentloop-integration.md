---
title: "第26讲：技能系统 AgentLoop 深度集成 — 上下文注入与匹配策略"
date: 2026-06-25
tags:
  - elution
  - lesson-26
  - skill
  - integration
  - agent-loop
  - context-injection
phase: 6b
---

# 第26讲：技能系统 AgentLoop 深度集成

## 核心目标

将 SkillRegistry/SkillLoader 与 AgentLoop 的 prompt 构建流程打通，实现用户输入自动匹配技能并注入上下文。

## 逆向分析

### Hermes 技能注入流程

1. **系统提示中的技能索引**: `<available_skills>` 块列出所有技能名称和描述
2. **运行时匹配**: 用户消息触发 skill_view → 按名称加载技能内容 → 注入本轮对话
3. **三层匹配策略**: 触发词匹配 (triggers) > 分类匹配 (category) > 模糊名称匹配
4. **缓存机制**: manifest 对比 + TTL 避免重复全量扫描

### 关键发现

- Hermes 在 prompt_builder.py 中构建技能索引，但运行时匹配是通过 skill_view 工具
- Elution 选择了"主动注入"模式：AgentLoop.run() 前自动匹配技能并增强消息
- SkillRegistry.__len__ 使空实例为 falsy → `registry or SkillRegistry()` 总是创建新实例 → Bug

## 实现模块

```
src/core/skill_integration.py
├── SkillContextInjector     — 初始化/缓存/三级匹配/上下文构建
├── SkillPromptMixin         — AgentLoop 混入类 (inject/get_summary)
└── attach_skill_injector()  — 附加注入器到 AgentLoop 实例
```

### SkillContextInjector

```python
injector = SkillContextInjector(skills_dir="~/.elution/skills")
injector.initialize()  # 扫描 + 加载

context = injector.get_context("帮我调试 Python 代码")
# → "[Relevant Skills]\n\n# Python Debug\n..."
```

三级匹配策略:
1. **触发词匹配** (最高优先级): `registry.find_by_trigger(query)` — 精确匹配 triggers 列表
2. **分类匹配**: `registry.find_by_category(category_hint)` — 用户指定分类时
3. **模糊名称匹配**: `skill.name.lower() in query_lower` — 查询中包含技能名

### 缓存与增量更新

```python
# Manifest 对比: {skill_name: "content_length:mtime"}
current = _scan_manifest_disk()
if current == self._scan_manifest:
    return 0  # 缓存命中

# 增量更新
added = new_names - old_names      # 新技能 → 加载
common_changed = hash mismatch      # 已变更 → reload
removed = old_names - new_names     # 已删除 → deregister
```

### SkillPromptMixin

AgentLoop 混入类，将技能注入集成到 prompt 构建:

```python
class AgentLoopWithSkills(SkillPromptMixin, AgentLoop):
    pass

# 或运行时附加
attach_skill_injector(agent_loop, injector)
```

混入后的 run() 流程:
```
用户消息 → inject_skill_context() → get_context() → 增强消息 → 原有 run()
```

### attach_skill_injector()

运行时附加模式，包装 run()/run_stream():

```python
agent_loop._skill_injector = injector
original_run = agent_loop.run

async def wrapped_run(user_message):
    enhanced = agent_loop.inject_skill_context(user_message)
    return await original_run(enhanced)

agent_loop.run = wrapped_run
```

## 注入格式

```
[Relevant Skills]

# Python Debug
你是Python调试专家。请遵循以下步骤:
1. 分析错误信息
2. 定位可能的原因
3. 提供修复方案

---

[User Message]
帮我调试这个 Python 代码: print(hello)
```

## 限制与安全

- MAX_INJECT_SKILLS = 5: 最多注入 5 个技能
- MAX_SKILL_CHARS = 4096: 单个技能截断上限
- SKILLS_CACHE_TTL = 60s: 缓存过期时间

## Bug 修复

**SkillRegistry.__len__ falsy 问题**:
- 原代码: `self.registry or SkillRegistry()` — 空注册表 len=0 为 falsy，永远创建新实例
- 修复: `registry if registry is not None else SkillRegistry()` — 用 None 检查

## 测试覆盖

- 38/38 全绿
- 覆盖: 三级匹配、缓存命中、增量更新、注入格式、截断、混入模式、运行时附加

## 逆向来源

- Hermes: prompt_builder.py 技能索引构建
- Hermes: skill_view 工具 (按名称加载技能内容)
- Hermes: 系统提示中的 `<available_skills>` 块

[[lesson-25-session-persistence]] → [[lesson-26-skill-agentloop-integration]] → [[lesson-27-template-engine]]
