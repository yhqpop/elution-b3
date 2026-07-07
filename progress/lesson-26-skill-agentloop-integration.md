---
title: "进度：第26讲 技能系统 AgentLoop 深度集成"
date: 2026-06-25
tags: [elution, progress, lesson-26]
status: completed
---

# 进度：第26讲 技能系统 AgentLoop 深度集成

## 状态

- **阶段**: Phase 6b
- **状态**: ✓ 已完成
- **完成日期**: 2026-06-25

## 代码产出

- `src/core/skill_integration.py`: 160 行 (SkillContextInjector + SkillPromptMixin + attach_skill_injector)
- `tests/test_skill_integration.py`: 38 个测试

## 核心组件

### SkillContextInjector
- 初始化时扫描 skills_dir,加载所有技能到 SkillRegistry
- manifest 对比 + TTL 缓存 — 增量更新,避免全量重扫
- 三级匹配策略:
  1. 触发词匹配 (triggers) — 最高优先级
  2. 分类匹配 (category_hint) — 当用户指定分类时
  3. 模糊名称匹配 — 查询中包含技能名
- 自动截断超长技能 (MAX_SKILL_CHARS = 4096)
- 最大注入技能数 (MAX_INJECT_SKILLS = 5)

### SkillPromptMixin
- AgentLoop 混入类 — inject_skill_context() / get_skills_summary()
- 有匹配时注入 `[Relevant Skills]` + 技能指令 + `[User Message]`
- 无匹配时透传原始消息

### attach_skill_injector()
- 将 SkillContextInjector 附加到 AgentLoop 实例
- 自动包装 run() / run_stream() 方法

## Bug 修复

- `SkillRegistry.__len__` 使空实例为 falsy,`registry or SkillRegistry()` 总是创建新实例 → 改为 `registry if registry is not None else SkillRegistry()`

## 测试统计

- 技能集成测试: 38/38 全绿
- 全量回归: **457/457 全绿** (2 flaky 单独运行通过)

## 逆向来源

- Hermes prompt_builder.py 技能索引
- Hermes skill_view 工具 (按名称加载技能内容)
- Hermes 系统提示中的 `<available_skills>` 块
