---
title: "进度：第 3 讲 — 提示构建器"
date: 2026-06-25
tags: [elution, progress, prompt-builder]
status: complete
---

## 状态: 已完成 ✓

## 产出文件
- `src/prompt/prompt_builder.py` — 提示构建函数

## 完成内容
- 逆向 Hermes 三提示分层架构 (Stable/Context/Volatile)
- 条件注入机制 (模型/工具/平台门控)
- 技能索引双层缓存 (LRU + 磁盘快照)
- 上下文文件优先级加载
- 环境探测 (本地/远程后端)

## 依赖
- lesson-01: Agent Loop
- lesson-02: 记忆系统

## 测试
- 集成测试覆盖 (test_integration.py)

## 阻塞
无