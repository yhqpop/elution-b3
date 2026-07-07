---
title: "进度：第27讲 技能模板引擎"
date: 2026-06-25
tags: [elution, progress, lesson-27]
status: completed
---

# 进度：第27讲 技能模板引擎

## 状态

- **阶段**: Phase 6c
- **状态**: ✓ 已完成
- **完成日期**: 2026-06-25

## 代码产出

- `src/skills/template_engine.py`: 320 行 (TemplateEngine + 过滤器 + 回退后端)
- `tests/test_template_engine.py`: 37 个测试

## 核心组件

### TemplateEngine
- Jinja2 后端 (推荐) / string.Template 回退 (优雅降级)
- render() / render_file() / render_string() 三层 API
- 文件级 mtime 缓存,auto_reload 支持

### 内置过滤器
- `truncate(length, suffix)` — 截断文本
- `word_count` / `char_count` — 统计
- `indent_text(spaces)` — 缩进
- `uppercase_first` — 首字母大写
- `join_list(sep)` — 连接列表

### 自动上下文 (auto_context)
每次渲染自动注入: now, now_iso, now_date, platform, hostname, home_dir, cwd, python_version

### 部分模板
partials_dir 目录下的 *.tpl 自动注入到 `_partials` 上下文中

### 模块级便利函数
- `render_template(template_str, context)` — 快速渲染字符串
- `render_template_file(file_path, context, partials_dir)` — 快速渲染文件
- `get_engine(template_dir)` — 单例引擎

## Bug 修复

- `StrictUndefined` 在 `{% if undefined_var %}` 中也报错 → 改为 `Undefined` (未定义变量渲染为空字符串)

## 测试统计

- 模板引擎测试: 37/37 全绿
- 全量回归: **494/494 全绿** (2 flaky 单独运行通过)
