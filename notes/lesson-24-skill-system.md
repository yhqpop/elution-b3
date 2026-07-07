---
title: "第24讲 技能系统"
date: 2026-06-25
tags: [elution, note, lesson-24]
---

# 第24讲 技能系统

## 学习目标

实现可复用的技能模块加载系统，支持 YAML frontmatter 定义、触发词匹配和文件系统加载。

## 架构设计

### 三层分离

```
Skill (数据) ← SkillRegistry (索引) ← SkillLoader (IO)
```

- **Skill**: 纯数据类 + YAML 解析/序列化
- **SkillRegistry**: 内存索引 (名称/触发词/分类)
- **SkillLoader**: 文件系统扫描 + 加载

### SKILL.md 格式

```yaml
---
name: deploy
description: Deploy applications
category: devops
triggers:
  - "deploy"
  - "release"
---

# Deploy

1. Build the app
2. Run tests
3. Push to server
```

### 触发词匹配

用户输入 "How to deploy?" → `find_by_trigger()` → 返回 `deploy` 技能。

### YAML 容错

YAML 解析失败时，正则提取 `name:` 字段作为降级，绝不崩溃。

## 调试经验

| 问题 | 原因 | 修复 |
|------|------|------|
| YAML 解析失败导致 name 丢失 | `yaml.safe_load` 抛异常 | 正则 `^name:\s*(.+)` 降级提取 |
| 无 frontmatter 报错 | 强制要求 name | 降级为 "unnamed" 或从路径推导 |
| 工具 handler 签名 | 接收位置参数 args | `def handler(args)` |

## 逆向来源

- Hermes: `~/.hermes/skills/` 目录结构
- Hermes: SKILL.md YAML frontmatter + markdown body 格式
- 改造: 简化为纯 Python 实现，依赖 PyYAML