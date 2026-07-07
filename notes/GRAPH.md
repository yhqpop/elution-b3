---
title: "Notes 知识关系图谱"
tags: [elution, notes, graph]
---
# Notes 知识关系图谱

本文件定义 `notes/` 目录的知识依赖网络。Obsidian 图谱视图将据此渲染独立的知识关系，严禁与 progress 混叠。

## 概念依赖树

```
lesson-01 (Agent 核心架构)
  ├── lesson-02 (记忆系统 & 工具注册)
  │     ├── lesson-03 (Prompt 构建器)
  │     ├── lesson-04 (上下文压缩器)
  │     │     └── lesson-05 (Agent Loop 压缩集成)
  │     │           └── lesson-12 (Agent Loop 集成验证)
  │     ├── lesson-06 (工具模块实现)
  │     │     ├── lesson-09 (Patch 工具)
  │     │     └── lesson-10 (Web Search 工具)
  │     ├── lesson-07 (集成测试方法)
  │     │     └── lesson-11 (Search Files 工具测试)
  │     └── lesson-08 (Multi-Agent 协调)
  └── lesson-13 (技能系统 & 模板引擎)
```

## 标签分类

- `#architecture` — 01, 02, 08
- `#memory` — 02
- `#prompt` — 03
- `#compression` — 04, 05, 12
- `#tools` — 02, 06, 09, 10, 11
- `#testing` — 07, 11
- `#skill` — 13

## 关联规则

- notes 内部仅使用 `[[lesson-XX-...]]` 互链
- 禁止直接链接 progress 目录文件
- 交叉引用统一通过 Obsidian 标签视图完成
